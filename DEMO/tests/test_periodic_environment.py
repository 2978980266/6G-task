import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from skylines_demo.bootstrap import load_runtime
from skylines_demo.config import RiskCommConfig
from skylines_demo.data.episodes import subset
from skylines_demo.env.risk_comm_env import RiskCommEnv
from skylines_demo.risk_dreamer.dynamic_adapter import DynamicCatalogue
from skylines_demo.types import FrameRecord, VehicleReplay, VehicleSnapshot, Vector3, RiskSchedulingAction


def synthetic_context(change_future=False):
    frames = []
    for i in range(40):
        t = i * .25
        vehicles = {101: VehicleSnapshot(101, Vector3(-20 + 10*t, 0., 0.), 10., 0., 90., 'a'),
                    202: VehicleSnapshot(202, Vector3(0., 0., -20 + 10*t), 10., 0., 0., 'b')}
        if change_future and i >= 5:
            vehicles[202] = replace(vehicles[202], position=Vector3(80., 0., -20 + 10*t))
        frames.append(FrameRecord(i, i, '', '', t, t, .25, vehicles))
    return VehicleReplay(tuple(frames))


class PeriodicEnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch('skylines_demo.bootstrap.load_vehicle_replay', return_value=synthetic_context()):
            cls.base = load_runtime('DEMO/data/config/intersection.yaml')
        cls.config = RiskCommConfig(risk_mode='pair-events', ego_eta_mode='causal-self-motion')

    def env(self, changed=False):
        context = synthetic_context(changed)
        runtime = replace(self.base, replay=subset(context, 0, 23),
                          config=replace(self.base.config, rsu=replace(self.base.config.rsu,
                                         position=Vector3(0., 20., 0.))))
        return RiskCommEnv(runtime, self.config, label_replay=context)

    def test_future_labels_and_validity_do_not_change_online_prefix(self):
        envs = [self.env(False), self.env(True)]
        slots = [DynamicCatalogue(8, False), DynamicCatalogue(8, False)]
        observations = [env.reset() for env in envs]
        for _ in range(5):
            encoded = [slot.encode(obs, self.config) for slot, obs in zip(slots, observations)]
            self.assertEqual(observations[0].tasks, observations[1].tasks)
            for key in encoded[0]:
                np.testing.assert_array_equal(encoded[0][key], encoded[1][key])
            observations = [env.step(RiskSchedulingAction()).next_observation for env in envs]

    def test_unknown_queries_are_executed_but_not_scored(self):
        env = self.env()
        obs = env.reset()
        executed = scored = 0
        reward = 0.
        while obs is not None:
            result = env.step(RiskSchedulingAction())
            executed += len(result.risk_decisions)
            scored += len(result.event_results)
            reward += result.reward
            obs = result.next_observation
        summary = env.objective_summary
        self.assertTrue(summary['evaluation_complete'])
        self.assertGreater(summary['unscored_query_count'], 0)
        self.assertEqual(executed, summary['query_count'])
        self.assertEqual(scored, summary['catalog_task_count'])
        self.assertAlmostEqual(reward, -summary['objective_sum'])


if __name__ == '__main__':
    unittest.main()
