"""Offline pairwise crossing and censoring regressions (standard-library runner)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skylines_demo.risk.pair_events import build_pair_events, label_query
from skylines_demo.types import FrameRecord, Vector3, VehicleReplay, VehicleSnapshot


def config(**overrides):
    values = dict(event_horizon_seconds=1.5, conflict_time_gap_seconds=1.5,
                  crossing_heading_min_deg=45.0, crossing_heading_max_deg=135.0,
                  event_max_height_difference_m=3.0)
    values.update(overrides)
    return SimpleNamespace(**values)


def replay_from_paths(paths, times=None):
    count = len(next(iter(paths.values())))
    times = list(map(float, range(count))) if times is None else times
    frames = []
    for step, time in enumerate(times):
        vehicles = {
            vid: VehicleSnapshot(vid, Vector3(*path[step]), 1.0, 0.0, 0.0, "test")
            for vid, path in paths.items() if path[step] is not None
        }
        frames.append(FrameRecord(step, step, "", "", time, time, 1.0, vehicles))
    return VehicleReplay(tuple(frames))


def crossing_replay(second_time=4.0, second_y=0.0, count=10):
    return replay_from_paths({
        1: [(t - 4.0, 0.0, 0.0) for t in range(count)],
        2: [(0.0, second_y, t - second_time) for t in range(count)],
    })


class PairEventTests(unittest.TestCase):
    def test_perpendicular_crossing_has_interpolated_times_and_sorted_ids(self):
        replay = crossing_replay(second_time=4.75)
        events = build_pair_events(replay, config())
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual((event.first_id, event.second_id), (1, 2))
        self.assertEqual(event.point, Vector3(0.0, 0.0, 0.0))
        self.assertAlmostEqual(event.first_time, 4.0)
        self.assertAlmostEqual(event.second_time, 4.75)
        self.assertAlmostEqual(event.heading_difference_deg, 90.0)
        self.assertAlmostEqual(event.time_gap_seconds, 0.75)

    def test_arrival_gap_is_inclusive_and_rejects_later_passage(self):
        self.assertEqual(len(build_pair_events(crossing_replay(5.5), config())), 1)
        self.assertEqual(build_pair_events(crossing_replay(5.50001), config()), ())

    def test_same_direction_and_opposite_direction_are_not_crossings(self):
        for path in ([(-1., 0., 0.), (1., 0., 0.)],
                     [(1., 0., 0.), (-1., 0., 0.)]):
            replay = replay_from_paths({1: [(-1., 0., 0.), (1., 0., 0.)], 2: path})
            self.assertEqual(build_pair_events(replay, config()), ())

    def test_heading_bounds_are_inclusive(self):
        for slope in (1.0, -1.0):
            replay = replay_from_paths({1: [(-1., 0., 0.), (1., 0., 0.)],
                                        2: [(-1., 0., -slope), (1., 0., slope)]})
            self.assertEqual(len(build_pair_events(replay, config())), 1)
        replay = replay_from_paths({1: [(-1., 0., 0.), (1., 0., 0.)],
                                    2: [(-1., 0., -.5), (1., 0., .5)]})
        self.assertEqual(build_pair_events(replay, config()), ())

    def test_overpass_uses_interpolated_heights(self):
        self.assertEqual(len(build_pair_events(crossing_replay(second_y=3.), config())), 1)
        self.assertEqual(build_pair_events(crossing_replay(second_y=3.01), config()), ())
        replay = replay_from_paths({1: [(-1., 0., 0.), (1., 8., 0.)],
                                    2: [(0., 0., -1.), (0., 0., 1.)]})
        self.assertEqual(build_pair_events(replay, config()), ())

    def test_missing_vehicle_frame_never_creates_connecting_segment(self):
        replay = replay_from_paths({1: [(-1., 0., 0.), None, (1., 0., 0.)],
                                    2: [(0., 0., -1.), (0., 0., 0.), (0., 0., 1.)]})
        self.assertEqual(build_pair_events(replay, config()), ())

    def test_global_step_gap_never_creates_connecting_segment(self):
        replay = replay_from_paths({1: [(-1., 0., 0.), (1., 0., 0.)],
                                    2: [(0., 0., -1.), (0., 0., 1.)]})
        replay = replace(replay, frames=(replay.frames[0], replace(replay.frames[1], step_index=2)))
        self.assertEqual(build_pair_events(replay, config()), ())

    def test_timestamp_gap_with_consecutive_step_indices_is_not_connected(self):
        replay = replay_from_paths({1: [(-2., 0., 0.), (-1., 0., 0.), (1., 0., 0.), (2., 0., 0.)],
                                    2: [(0., 0., -2.), (0., 0., -1.), (0., 0., 1.), (0., 0., 2.)]},
                                   times=[0., 1., 3., 4.])
        self.assertEqual(build_pair_events(replay, config()), ())

    def test_shared_vertex_is_deduplicated_but_revisit_is_retained(self):
        replay = replay_from_paths({1: [(-1., 0., 0.), (0., 0., 0.), (1., 0., 0.),
                                       (0., 0., 0.), (-1., 0., 0.)],
                                    2: [(0., 0., -1.), (0., 0., 0.), (0., 0., 1.),
                                        (0., 0., 0.), (0., 0., -1.)]})
        events = build_pair_events(replay, config(conflict_time_gap_seconds=.1))
        self.assertEqual([(e.first_time, e.second_time) for e in events], [(1., 1.), (3., 3.)])


class QueryLabelTests(unittest.TestCase):
    def test_horizon_is_inclusive_and_uses_ego_passage_time(self):
        replay = crossing_replay(second_time=5.5)
        events = build_pair_events(replay, config())
        label = label_query(replay, events, 1, 3, config(event_horizon_seconds=1.))
        self.assertEqual((label.true_risk, label.related_vehicle_ids, label.evaluable),
                         (True, (2,), True))
        before = label_query(replay, events, 1, 2, config(event_horizon_seconds=1.))
        self.assertEqual((before.true_risk, before.evaluable), (False, True))
        reverse = label_query(replay, events, 2, 4, config())
        self.assertEqual((reverse.true_risk, reverse.related_vehicle_ids), (True, (1,)))

    def test_other_passage_can_precede_now(self):
        replay = crossing_replay(second_time=2.5)
        label = label_query(replay, build_pair_events(replay, config()), 1, 4, config())
        self.assertEqual((label.true_risk, label.evaluable), (True, True))

    def test_late_recording_and_missing_past_are_unknown(self):
        replay = crossing_replay(second_time=6.)
        events = build_pair_events(replay, config())
        for step in (0, 1, 7, 8, 9):
            label = label_query(replay, events, 1, step, config())
            self.assertFalse(label.evaluable)
            self.assertEqual(label.reason, "recording_context_incomplete")

    def test_negative_only_with_complete_context(self):
        replay = crossing_replay(second_time=6.)
        label = label_query(replay, build_pair_events(replay, config()), 1, 3, config())
        self.assertEqual((label.true_risk, label.related_vehicle_ids, label.evaluable),
                         (False, (), True))
        self.assertEqual(label.reason, "complete")

    def test_other_missing_presence_is_unknown_even_without_known_event(self):
        replay = crossing_replay(second_time=6.)
        frames = list(replay.frames)
        frames[4] = replace(frames[4], vehicles={1: frames[4].vehicles[1]})
        replay = replace(replay, frames=tuple(frames))
        label = label_query(replay, build_pair_events(replay, config()), 1, 3, config())
        self.assertFalse(label.evaluable)
        self.assertEqual(label.reason, "other_context_incomplete")

    def test_visit_roi_entry_exit_does_not_censor_complete_negative(self):
        replay = crossing_replay(second_time=6.)
        frames = list(replay.frames)
        for i, frame in enumerate(frames):
            vehicles = dict(frame.vehicles)
            if i < 3 or i > 5:
                vehicles.pop(2)
            frames[i] = replace(frame, vehicles=vehicles)
        replay = replace(replay, frames=tuple(frames),
                         identities={2: {"session_id": "test", "track_id": 2, "visit_id": 1}})
        label = label_query(replay, (), 1, 3, config())
        self.assertEqual((label.true_risk, label.evaluable, label.reason), (False, True, "complete"))
        legacy = replace(replay, identities={})
        self.assertEqual(label_query(legacy, (), 1, 3, config()).reason, "other_context_incomplete")

    def test_visit_interior_gap_is_unknown(self):
        replay = crossing_replay(second_time=6.)
        frames = list(replay.frames)
        frames[4] = replace(frames[4], vehicles={1: frames[4].vehicles[1]})
        replay = replace(replay, frames=tuple(frames),
                         identities={2: {"session_id": "test", "track_id": 2, "visit_id": 1}})
        self.assertEqual(label_query(replay, (), 1, 3, config()).reason, "other_context_incomplete")

    def test_timestamp_gap_in_context_is_unknown(self):
        replay = crossing_replay(second_time=6.)
        frames = tuple(replace(frame, elapsed_seconds=frame.elapsed_seconds + (1. if i >= 4 else 0.))
                       for i, frame in enumerate(replay.frames))
        replay = replace(replay, frames=frames)
        self.assertEqual(label_query(replay, (), 1, 3, config()).reason, "recording_context_incomplete")

    def test_ego_gap_or_exit_is_unknown(self):
        for missing_step in (4, 5):
            replay = crossing_replay(second_time=6.)
            frames = list(replay.frames)
            frames[missing_step] = replace(frames[missing_step], vehicles={2: frames[missing_step].vehicles[2]})
            replay = replace(replay, frames=tuple(frames))
            label = label_query(replay, (), 1, 3, config())
            self.assertFalse(label.evaluable)
            self.assertEqual(label.reason, "ego_future_incomplete")

    def test_evaluability_does_not_depend_on_observed_truth(self):
        replay = crossing_replay(count=6)
        events = build_pair_events(replay, config())
        positive = label_query(replay, events, 1, 3, config())
        empty = label_query(replay, (), 1, 3, config())
        self.assertTrue(positive.true_risk)
        self.assertEqual((positive.evaluable, positive.reason), (empty.evaluable, empty.reason))
        self.assertFalse(positive.evaluable)

    def test_absent_ego_or_invalid_decision_is_unknown(self):
        replay = crossing_replay()
        for vehicle, step in ((99, 3), (1, -1), (1, 10)):
            self.assertFalse(label_query(replay, (), vehicle, step, config()).evaluable)


if __name__ == "__main__":
    unittest.main()
