from __future__ import annotations

import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skylines_demo.data.vehicle_loader import load_vehicle_replay
from skylines_demo.types import VehicleReplay


LEGACY_COLUMNS = (
    "recordTimeUtc", "simulationFrame", "gameTime", "vehicleId", "x", "y", "z",
    "angleX", "angleY", "speed", "prefabName", "sessionSeconds",
)
IDENTITY_COLUMNS = ("sessionId", "trackId", "visitId")


def sample(frame=100, vehicle=42, track=7, visit=1, session="session-a", **changes):
    row = dict(
        recordTimeUtc=f"2026-11-16T13:11:{frame - 100:02d}Z",
        simulationFrame=frame, gameTime=f"game-{frame}", vehicleId=vehicle,
        x=frame, y=0, z=1, angleX=0, angleY=90, speed=2, prefabName="Sedan",
        sessionSeconds=(frame - 100) * 0.5, sessionId=session, trackId=track,
        visitId=visit,
    )
    row.update(changes)
    return row


class VehicleIdentityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def write(self, name, rows, columns=LEGACY_COLUMNS + IDENTITY_COLUMNS):
        path = self.root / name
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        return path

    def assert_invalid(self, rows, pattern, **kwargs):
        path = self.write("bad.csv", rows)
        with self.assertRaisesRegex(ValueError, pattern):
            load_vehicle_replay(path, **kwargs)

    def test_legacy_ids_and_optional_default_metadata(self):
        path = self.write("legacy.csv", [sample(), sample(101)], LEGACY_COLUMNS)
        replay = load_vehicle_replay(path)
        self.assertEqual(replay.vehicle_ids, (42,))
        self.assertEqual(replay.identities, {})
        default = VehicleReplay(frames=())
        self.assertEqual(default.identities, {})
        self.assertIsNot(default.identities, VehicleReplay(frames=()).identities)

    def test_identity_survives_split_files_and_row_order(self):
        rows = [sample(), sample(100, vehicle=99, track=2), sample(101),
                sample(102, visit=2)]
        self.write("b.csv", [rows[2], rows[1]])
        self.write("a.csv", [rows[3], rows[0]])
        split = load_vehicle_replay(self.root)
        combined_path = self.write("combined.csv", list(reversed(rows)))
        combined = load_vehicle_replay(combined_path)
        self.assertEqual(split, combined)
        self.assertEqual(split.vehicle_ids, (1, 2, 3))
        self.assertEqual(split.identities, {
            1: dict(session_id="session-a", track_id=2, visit_id=1, original_vehicle_id=99),
            2: dict(session_id="session-a", track_id=7, visit_id=1, original_vehicle_id=42),
            3: dict(session_id="session-a", track_id=7, visit_id=2, original_vehicle_id=42),
        })
        self.assertEqual(tuple(split.frames[0].vehicles), (1, 2))
        self.assertEqual(tuple(split.frames[1].vehicles), (2,))
        self.assertEqual(tuple(split.frames[2].vehicles), (3,))
        self.assertEqual(split.frames[2].vehicles[3].vehicle_id, 3)

    def test_missing_sample_stays_absent_and_timing_is_preserved(self):
        path = self.write("gaps.csv", [sample(), sample(101, vehicle=99, track=2),
                                      sample(103, sessionSeconds=2.25)])
        replay = load_vehicle_replay(path, fallback_step_seconds=0.25)
        identity = next(k for k, v in replay.identities.items() if v["track_id"] == 7)
        self.assertIn(identity, replay.frames[0].vehicles)
        self.assertNotIn(identity, replay.frames[1].vehicles)
        self.assertIn(identity, replay.frames[2].vehicles)
        self.assertEqual([f.simulation_frame for f in replay.frames], [100, 101, 103])
        self.assertEqual([f.elapsed_seconds for f in replay.frames], [0, 0.5, 2.25])
        self.assertEqual([f.delta_seconds for f in replay.frames], [0.5, 1.75, 0.25])

    def test_duplicate_frame_identity_is_rejected_across_files(self):
        self.write("a.csv", [sample()])
        self.write("b.csv", [sample()])
        with self.assertRaisesRegex(ValueError, "[Dd]uplicate.*identity"):
            load_vehicle_replay(self.root)

    def test_legacy_duplicate_frame_vehicle_is_rejected(self):
        path = self.write("legacy.csv", [sample(), sample()], LEGACY_COLUMNS)
        with self.assertRaisesRegex(ValueError, "[Dd]uplicate"):
            load_vehicle_replay(path)

    def test_conflicting_frame_metadata_is_rejected(self):
        for field, value in (("sessionSeconds", 1), ("gameTime", "other"),
                             ("recordTimeUtc", "other")):
            with self.subTest(field=field):
                self.assert_invalid([sample(), sample(vehicle=99, track=2, **{field: value})],
                                    "[Cc]onflicting.*metadata")

    def test_track_cannot_change_source_id_or_prefab(self):
        for changes in (dict(vehicleId=99), dict(prefabName="Truck")):
            with self.subTest(changes=changes):
                self.assert_invalid([sample(), sample(101, **changes)],
                                    "[Ii]dentity conflict")

    def test_source_vehicle_cannot_have_two_simultaneous_identities(self):
        for changes in (dict(visit=2), dict(track=8)):
            with self.subTest(changes=changes):
                self.assert_invalid([sample(), sample(**changes)], "[Ii]dentity conflict")

    def test_visits_cannot_interleave(self):
        self.assert_invalid([sample(), sample(101, visit=2), sample(102)],
                            "[Ii]dentity conflict")

    def test_recycled_source_id_can_start_a_new_track(self):
        path = self.write("recycled.csv", [sample(), sample(101, track=8, prefabName="Truck")])
        replay = load_vehicle_replay(path)
        self.assertEqual(len(replay.vehicle_ids), 2)
        self.assertNotEqual(tuple(replay.frames[0].vehicles), tuple(replay.frames[1].vehicles))

    def test_multiple_sessions_with_overlapping_or_reset_time_are_rejected(self):
        for other in (sample(session="b"), sample(101, session="b", sessionSeconds=0),
                      sample(102, session="b", sessionSeconds=0.25)):
            with self.subTest(other=other):
                self.assert_invalid([sample(), sample(101), other], "[Ss]ession")

    def test_nonoverlapping_sessions_keep_distinct_identities(self):
        path = self.write("sessions.csv", [sample(), sample(101, session="b")])
        replay = load_vehicle_replay(path)
        self.assertEqual(len(replay.identities), 2)
        self.assertEqual({v["session_id"] for v in replay.identities.values()}, {"session-a", "b"})

    def test_incomplete_or_missing_identity_is_rejected(self):
        for field in IDENTITY_COLUMNS:
            with self.subTest(field=field):
                self.assert_invalid([sample(**{field: ""})], "[Ii]dentity")
        path = self.write("partial.csv", [sample()], LEGACY_COLUMNS + ("sessionId",))
        with self.assertRaisesRegex(ValueError, "[Ii]dentity"):
            load_vehicle_replay(path)

    def test_legacy_and_identity_files_cannot_be_mixed(self):
        self.write("a.csv", [sample()], LEGACY_COLUMNS)
        self.write("b.csv", [sample(101)])
        with self.assertRaisesRegex(ValueError, "[Mm]ix.*legacy"):
            load_vehicle_replay(self.root)

    def test_nonfinite_numeric_fields_are_rejected(self):
        for field in ("x", "y", "z", "speed", "angleX", "angleY", "sessionSeconds",
                      "simulationFrame", "vehicleId", "trackId", "visitId"):
            for value in ("nan", "inf", "-inf"):
                with self.subTest(field=field, value=value):
                    self.assert_invalid([sample(**{field: value})], "finite")

    def test_fractional_integer_identifiers_are_rejected(self):
        for field in ("simulationFrame", "vehicleId", "trackId", "visitId"):
            with self.subTest(field=field):
                self.assert_invalid([sample(**{field: "1.5"})], "integer")

    def test_large_identifiers_are_not_rounded_into_duplicates(self):
        path = self.write("large.csv", [sample(track=9007199254740992),
                                        sample(vehicle=99, track=9007199254740993)])
        replay = load_vehicle_replay(path)
        self.assertEqual({v["track_id"] for v in replay.identities.values()},
                         {9007199254740992, 9007199254740993})

    def test_fallback_step_must_be_positive_and_finite(self):
        for value in (0, -1, float("nan"), float("inf")):
            with self.subTest(value=value):
                self.assert_invalid([sample()], "fallback_step_seconds", fallback_step_seconds=value)

    def test_session_time_must_increase(self):
        for value in (-0.5, 0):
            with self.subTest(value=value):
                self.assert_invalid([sample(), sample(101, sessionSeconds=value)], "sessionSeconds")

    def test_fallback_timing_without_session_seconds_is_preserved(self):
        path = self.write("fallback.csv", [sample(sessionSeconds=""),
                                           sample(101, sessionSeconds="")])
        replay = load_vehicle_replay(path, fallback_step_seconds=0.25)
        self.assertEqual([f.elapsed_seconds for f in replay.frames], [0, 0.25])
        self.assertEqual([f.session_seconds for f in replay.frames], [None, None])

    def test_legacy_per_vehicle_recording_timestamp_is_supported(self):
        path = self.write("legacy.csv", [sample(), sample(vehicle=99, recordTimeUtc="later")],
                          LEGACY_COLUMNS)
        replay = load_vehicle_replay(path)
        self.assertEqual(replay.vehicle_ids, (42, 99))
        self.assertEqual(replay.frames[0].record_time_utc, "later")

    def test_real_identity_csv_counts(self):
        path = Path(__file__).resolve().parents[2] / "trajectories_0001.csv"
        if not path.exists():
            self.skipTest("Real trajectory CSV is not installed")
        replay = load_vehicle_replay(path)
        self.assertEqual(len(replay), 142)
        self.assertEqual(len(replay.vehicle_ids), 139)
        self.assertEqual(len({v["original_vehicle_id"] for v in replay.identities.values()}), 136)


if __name__ == "__main__":
    unittest.main()
