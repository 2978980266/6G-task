import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from skylines_demo.config import RiskCommConfig
from skylines_demo.types import RiskSnapshot, Vector3
from skylines_demo.risk.model import predict_pair


class PeriodicRiskTests(unittest.TestCase):
    def setUp(self):
        self.config = RiskCommConfig(risk_mode='pair-events', ego_eta_mode='causal-self-motion')
        self.ego = RiskSnapshot(1, 1, 0, -10., 0., 0., 0., 90., 10., 0., None)
        self.other = RiskSnapshot(2, 2, 0, 0., 0., -10., 0., 0., 0., 10., None)

    def test_pair_prediction_ignores_dummy_point_and_schedule(self):
        for point in (Vector3(0., 0., 0.), Vector3(999., 999., 999.)):
            p = predict_pair(self.ego, self.other, point, 0., (0.,), self.config, 100.)
            self.assertTrue(p.risk)
            self.assertAlmostEqual(p.ego_arrival_seconds, 1.)
            self.assertAlmostEqual(p.temporal_gap_seconds, 0.)

    def test_time_mismatch_and_parallel_are_negative(self):
        late = replace(self.other, z=-40.)
        self.assertFalse(predict_pair(self.ego, late, Vector3(0., 0., 0.), 0., (0.,), self.config).risk)
        parallel = replace(self.other, velocity_x=10., velocity_z=0., heading_deg=90.)
        self.assertFalse(predict_pair(self.ego, parallel, Vector3(0., 0., 0.), 0., (0.,), self.config).risk)

    def test_missing_motion_is_unknown_and_overpass_is_negative(self):
        unknown = replace(self.other, velocity_x=None)
        self.assertIsNone(predict_pair(self.ego, unknown, Vector3(0., 0., 0.), 0., (0.,), self.config).risk)
        overpass = replace(self.other, y=8.)
        self.assertFalse(predict_pair(self.ego, overpass, Vector3(0., 0., 0.), 0., (0.,), self.config).risk)


if __name__ == '__main__':
    unittest.main()
