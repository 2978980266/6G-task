import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from skylines_demo.types import FrameRecord, VehicleReplay
from skylines_demo.data.episodes import split_windows
from skylines_demo.risk.queries import public_queries
from skylines_demo.config import RiskCommConfig


class TemporalWindowTests(unittest.TestCase):
    def test_no_context_crosses_splits_and_frame_indices_restart(self):
        replay = VehicleReplay(tuple(FrameRecord(i, i, '', '', i / 4, i / 4, .25, {})
                                     for i in range(142)))
        windows = split_windows(replay)
        self.assertEqual([w.split for w in windows], ['train'] * 3 + ['validation', 'test'])
        sets = {s: {f.simulation_frame for w in windows if w.split == s
                    for f in w.label_context.frames} for s in ('train', 'validation', 'test')}
        self.assertFalse(sets['train'] & sets['validation'])
        self.assertFalse(sets['test'] & sets['validation'])
        self.assertLess(max(sets['train']) + 4, min(sets['validation']))
        for window in windows:
            self.assertEqual([f.step_index for f in window.replay.frames], list(range(23)))

    def test_public_queries_depend_only_on_present_ids_and_calendar(self):
        config = RiskCommConfig(risk_mode='pair-events', ego_eta_mode='causal-self-motion')
        views = public_queries((100, 200), 3, 23, config)
        self.assertEqual(len(views), 10)
        self.assertTrue(all(t.crossing_step is None and t.conflict_point_id == -1 for t in views))
        self.assertEqual({t.vehicle_id for t in views}, {100, 200})


if __name__ == '__main__':
    unittest.main()
