from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


class DelayedWorld:
    def transition(self, state, action, sample):
        if sample:
            raise AssertionError('Paired rollouts must use deterministic transitions.')
        return state[1], action.reshape(1, -1).sum(dim=1)

    def reward(self, state):
        previous, current = state
        return 2 * previous - 0.01 * current

    def feature(self, state):
        return state[0]

    def imagined_observation(self, state):
        return {}


class SilentActor:
    def sample(self, feature, observation, greedy):
        if not greedy:
            raise AssertionError('Continuation policy must be deterministic.')
        return SimpleNamespace(actions=torch.zeros(1, 1))


class CounterfactualTests(unittest.TestCase):
    def test_delayed_benefit_and_one_step_cost(self):
        from skylines_demo.risk_dreamer.counterfactual import imagined_return
        state = (torch.zeros(1), torch.zeros(1))
        agent = SimpleNamespace(world=DelayedWorld(), actor=SilentActor())
        for horizon, expected in ((1, -0.01), (2, 1.99), (3, 1.99)):
            send = imagined_return(agent, state, torch.ones(1, 1), horizon)
            skip = imagined_return(agent, state, torch.zeros(1, 1), horizon)
            self.assertAlmostEqual(send - skip, expected, places=5)
            self.assertEqual(skip, 0.)
        with self.assertRaises(ValueError):
            imagined_return(agent, state, torch.ones(1, 1), 0)

    def test_silence_wins_ties(self):
        from skylines_demo.risk_dreamer.counterfactual import choose_message
        key = ('D', 0, 2, 3)
        self.assertEqual(choose_message({None: -3., key: -3.}), None)
        self.assertEqual(choose_message({None: -3., key: -3.01}), None)
        self.assertEqual(choose_message({None: -3., key: -2.99}), key)
