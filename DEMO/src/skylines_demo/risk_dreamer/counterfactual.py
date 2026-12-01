"""Single-message interventions in the dynamic intersection Dreamer."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import math
from random import Random

import torch

from ..risk.scoring import OBJECTIVE_WEIGHTS
from ..types import RiskSchedulingAction
from .dynamic_adapter import DynamicCatalogue
from .dynamic_training import collect, environment, summarize


@torch.no_grad()
def imagined_return(agent, state, first_action, horizon):
    """Undiscounted return over a known number of remaining simulation steps."""
    if type(horizon) is not int or horizon < 1:
        raise ValueError('Require a positive integer horizon.')
    action = first_action
    total = 0.
    for step in range(horizon):
        state = agent.world.transition(state, action, sample=False)
        total += agent.world.reward(state).item()
        if step + 1 < horizon:
            observation = agent.world.imagined_observation(state)
            action = agent.actor.sample(agent.world.feature(state), observation, greedy=True).actions
    if not math.isfinite(total):
        raise ValueError('Nonfinite imagined return.')
    return total


def choose_message(returns):
    """Prefer silence on a tie, including when there are no legal proposals."""
    best = None
    for key, value in returns.items():
        if value > returns[best]:
            best = key
    return best


def proposals(slots, encoded, rng):
    """One uniformly sampled legal message per available link type."""
    counts, selected = {}, {}
    for key in slots.catalogue.legal_messages(encoded):
        kind = key[0]
        counts[kind] = counts.get(kind, 0) + 1
        if rng.randrange(counts[kind]) == 0:
            selected[kind] = key
    return tuple(selected.values())


def encode_action(slots, encoded, key, state):
    selected = () if key is None else (key,)
    slots.validate_selection(encoded, selected)
    action = state.deter.new_zeros(1, slots.action_size)
    if key is not None:
        kind, sender, receiver, obj = key
        action[0, :4] = action.new_tensor((('U', 'D', 'R').index(kind) + 1, sender, receiver, obj))
    return slots.to_action(selected), action


def observe(agent, slots, observation, risk, prior):
    encoded = slots.encode(observation, risk)
    tensors = {name: torch.tensor(value).unsqueeze(0) for name, value in encoded.items()}
    if prior is None:
        prior = agent.world.initial(1, sample=False)
    return encoded, tensors, agent.world.posterior(prior, tensors, sample=False)


def execute(env, action):
    result = env.step(action)
    if result.invalid_action:
        raise AssertionError('Invalid counterfactual evaluation action.')
    return result


def replay_return(env, slots, agent, risk, state, first, horizon):
    """Independent simulator branch; only this offline audit reads its rewards."""
    branch, identities = deepcopy(env), deepcopy(slots)
    action, tensor = first
    total = 0.
    for step in range(horizon):
        result = execute(branch, action)
        total += result.reward
        if step + 1 < horizon:
            if result.next_observation is None:
                raise ValueError('Audit exceeds the remaining episode length.')
            prior = agent.world.transition(state, tensor, sample=False)
            encoded, tensors, state = observe(agent, identities, result.next_observation, risk, prior)
            choice = agent.actor.sample(agent.world.feature(state), tensors, greedy=True)
            identities.validate_selection(encoded, choice.selections[0])
            action, tensor = identities.to_action(choice.selections[0]), choice.actions
    return total


def audit_summary(rows):
    pairs = [row for row in rows if 'replay_delta' in row]
    if not pairs:
        return dict(pairs=0)
    predicted = [row['predicted_delta'] for row in pairs]
    observed = [row['replay_delta'] for row in pairs]
    signs = lambda value: int(value > 0.) - int(value < 0.)
    return dict(pairs=len(pairs), predicted_positive=sum(value > 0 for value in predicted),
                replay_positive=sum(value > 0 for value in observed),
                replay_zero=sum(value == 0 for value in observed),
                sign_agreement=sum(signs(left) == signs(right) for left, right in zip(predicted, observed)),
                mean_absolute_error=sum(abs(left - right) for left, right in zip(predicted, observed)) / len(pairs),
                send_cost_only_mae=sum(abs(-OBJECTIVE_WEIGHTS.send - value) for value in observed) / len(pairs))


@torch.no_grad()
def evaluate_window(agent, runtime, risk, entry, capacity, horizon, audit_stride, seed):
    window = entry[0]
    env = environment(runtime, risk, entry)
    slots = DynamicCatalogue(capacity, risk.enable_v2v_relay)
    rng = Random(seed + window.start)
    observation = env.reset()
    prior = None
    rows = []
    reward_sum = 0.
    for step in range(len(window.replay)):
        encoded, _, state = observe(agent, slots, observation, risk, prior)
        keys = (None,) + proposals(slots, encoded, rng)
        length = min(horizon, len(window.replay) - step)
        actions = {key: encode_action(slots, encoded, key, state) for key in keys}
        returns = {key: imagined_return(agent, state, tensor, length)
                   for key, (_, tensor) in actions.items()}
        selected = choose_message(returns)
        audit = (step + 1) % audit_stride == 0 or step + 1 == len(window.replay)
        measured = {}
        if audit and len(keys) > 1:
            measured = {key: replay_return(env, slots, agent, risk, state, first, length)
                        for key, first in actions.items()}
        for key in keys[1:]:
            row = dict(split=window.split, window_start=window.start, step=step, horizon=length,
                       message=asdict(actions[key][0]), selected=key == selected,
                       predicted_send=returns[key], predicted_skip=returns[None],
                       predicted_delta=returns[key] - returns[None])
            if measured:
                row.update(replay_send=measured[key], replay_skip=measured[None],
                           replay_delta=measured[key] - measured[None])
            rows.append(row)
        action, tensor = actions[selected]
        result = execute(env, action)
        reward_sum += result.reward
        prior = agent.world.transition(state, tensor, sample=False)
        observation = result.next_observation
    score = env.objective_summary
    if observation is not None or not score['evaluation_complete'] or not math.isclose(
            reward_sum, -score['objective_sum'], abs_tol=1e-6):
        raise AssertionError('Incomplete or inconsistent counterfactual policy evaluation.')
    return rows, score


def evaluate_counterfactual(agent, runtime, risk, entries, capacity, horizon, audit_stride, seed):
    if horizon < 1 or audit_stride < 1:
        raise ValueError('Horizon and audit stride must be positive.')
    results, rows = {}, []
    for split in ('validation', 'test'):
        scores, original, silent, split_rows = [], [], [], []
        for entry in (entry for entry in entries if entry[0].split == split):
            trace, score = evaluate_window(agent, runtime, risk, entry, capacity, horizon, audit_stride, seed)
            scores.append(score)
            split_rows.extend(trace)
            _, baseline = collect(environment(runtime, risk, entry), risk, agent, capacity, greedy=True)
            original.append(baseline)
            env = environment(runtime, risk, entry)
            observation = env.reset()
            while observation is not None:
                observation = execute(env, RiskSchedulingAction()).next_observation
            silent.append(env.objective_summary)
        rows.extend(split_rows)
        results[split] = dict(counterfactual=summarize(scores), original_actor=summarize(original),
                              silence=summarize(silent), audit=audit_summary(split_rows))
    return dict(horizon=horizon, audit_stride=audit_stride, proposal_seed=seed, splits=results, messages=rows)
