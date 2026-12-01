"""Causal identity bindings around the fixed Dreamer slot catalogue."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skylines_demo.config import RiskCommConfig
from skylines_demo.risk_dreamer.adapter import Catalogue, NODE_ACTIVE
from skylines_demo.risk_dreamer.dynamic_adapter import DynamicCatalogue
from skylines_demo.types import (
    DownlinkAction, LinkForecast, RelayAction, RiskObservation,
    RiskSchedulingAction, RiskSnapshot, RiskTaskView, RSUVehicleSummary,
    UplinkAction, Vector3,
)


def summary(vehicle_id, visible=()):
    return RSUVehicleSummary(vehicle_id, visible, visible, visible, None)


def snapshot(obj, source=0):
    return RiskSnapshot(obj, source, 0, 12., 2., 30., 6., 90., None, None, 0,
                        velocity_basis="unavailable")


def observation(step=0, ids=(80, 30), **changes):
    base = RiskObservation(
        step_index=step, simulation_frame=100 + step, game_time="00:01",
        record_time_utc="2026-01-01", elapsed_seconds=step * .3,
        delta_seconds=.3, active_vehicles=tuple(summary(i) for i in ids),
        tasks=(), uplink_candidates=(), downlink_candidates=(),
        relay_candidates=(), rsu_known_object_ids=(),
        step_times=tuple(i * .3 for i in range(step + 1)),
    )
    return replace(base, **changes)


class DynamicCatalogueTests(unittest.TestCase):
    def setUp(self):
        self.config = RiskCommConfig(ego_eta_mode="causal-self-motion")

    def test_entrant_after_step_zero_and_unbound_padding(self):
        dynamic = DynamicCatalogue(4, False)
        catalogue = dynamic.catalogue
        first = dynamic.encode(observation(), self.config)
        self.assertEqual(catalogue.vehicle_ids, (1, 2, 3, 4))
        self.assertFalse(first["nodes"][2:].any())
        self.assertFalse(first["candidates"][2:].any())
        self.assertFalse(first["candidates"][:, 2:].any())
        self.assertFalse(first["legal"][2:].any())
        self.assertFalse(first["legal"][:, 2:].any())
        later = observation(1, (80, 30, 10), active_vehicles=(
            summary(80), summary(30), summary(10, (30,))),
            receiver_known_observation_steps=((10, 30, 1),),
            uplink_candidates=(UplinkAction(10, 30),))
        encoded = dynamic.encode(later, self.config)
        self.assertIs(dynamic.catalogue, catalogue)
        self.assertEqual(set(catalogue.legal_messages(encoded)), {("U", 3, 0, 1)})
        dynamic.validate_selection(encoded, (("U", 3, 0, 1),))
        self.assertEqual(dynamic.to_action((("U", 3, 0, 1),)),
                         RiskSchedulingAction(uplinks=(UplinkAction(10, 30),)))
        with self.assertRaises(ValueError):
            dynamic.validate_selection(encoded, (("U", 1, 0, 3),))
        self.assertFalse(encoded["nodes"][3].any())

    def test_departed_identity_keeps_stale_state_and_is_never_reused(self):
        dynamic = DynamicCatalogue(4, False)
        dynamic.encode(observation(rsu_snapshots=(snapshot(30), snapshot(80, 30))), self.config)
        later = observation(2, (10,), rsu_known_object_ids=(80,),
                            rsu_snapshots=(snapshot(80, 30),),
                            receiver_known_observation_steps=((10, 80, 0),))
        encoded = dynamic.encode(later, self.config)
        self.assertEqual(encoded["nodes"][1, NODE_ACTIVE], 0.)
        self.assertEqual(encoded["nodes"][1, 11], 1.)
        self.assertAlmostEqual(encoded["nodes"][1, 8], 2 / 23.)
        self.assertEqual(encoded["candidates"][2, 1, 65], 1.)
        self.assertEqual(dynamic.to_action((("U", 3, 0, 2),)).uplinks,
                         (UplinkAction(10, 80),))
        returned = dynamic.encode(observation(3, (80, 5)), self.config)
        np.testing.assert_array_equal(returned["nodes"][:, NODE_ACTIVE], [0, 1, 0, 1])
        self.assertEqual(dynamic.to_action((("U", 4, 0, 2),)).uplinks,
                         (UplinkAction(5, 80),))

    def test_capacity_failure_is_atomic_and_counts_departed_slots(self):
        dynamic = DynamicCatalogue(3, False)
        dynamic.encode(observation(), self.config)
        with self.assertRaisesRegex(ValueError, "[Cc]apacity|exhaust"):
            dynamic.encode(observation(1, (10, 20)), self.config)
        with self.assertRaisesRegex(ValueError, "[Uu]nbound"):
            dynamic.to_action((("U", 3, 0, 1),))
        dynamic.encode(observation(2, (20,)), self.config)
        self.assertEqual(dynamic.to_action((("U", 3, 0, 1),)).uplinks,
                         (UplinkAction(20, 30),))
        with self.assertRaises(ValueError):
            dynamic.encode(observation(3, (10,)), self.config)

    def test_reset_starts_new_bindings_without_replacing_catalogue(self):
        dynamic = DynamicCatalogue(2, False)
        fixed = dynamic.catalogue
        dynamic.encode(observation(), self.config)
        dynamic.reset()
        self.assertIs(dynamic.catalogue, fixed)
        with self.assertRaises(ValueError):
            dynamic.to_action((("U", 1, 0, 2),))
        dynamic.encode(observation(ids=(900, 700)), self.config)
        self.assertEqual(dynamic.to_action((("D", 0, 2, 1),)).downlinks,
                         (DownlinkAction(900, 700),))

    def test_no_future_ids_or_synthetic_motion_are_bound(self):
        dynamic = DynamicCatalogue(3, False)
        # Large task labels, conflict IDs and time values are not vehicle IDs.
        public_task = RiskTaskView("future-9999", 80, 9999, Vector3(1, 0, 2), None, 9999)
        current = observation(tasks=(public_task,), step_times=(9999.,))
        encoded = dynamic.encode(current, self.config)
        self.assertFalse(encoded["nodes"][:, :12].any())
        self.assertFalse(encoded["nodes"][2].any())
        with self.assertRaises(ValueError):
            dynamic.to_action((("U", 3, 0, 1),))
        # The eventual ID is bound only when supplied in the next observation.
        dynamic.encode(observation(1, (9999,)), self.config)
        self.assertEqual(dynamic.to_action((("U", 3, 0, 1),)).uplinks,
                         (UplinkAction(9999, 30),))

    def test_every_observable_id_field_is_remapped_without_changing_payloads(self):
        dynamic = DynamicCatalogue(3, True)
        config = replace(self.config, enable_v2v_relay=True)
        task = RiskTaskView("T-90", 90, 80, Vector3(3, 4, 5), None, 7)
        forecast = LinkForecast(80, 2, (3, 4), (3,), 4, True, "test")
        original = observation(2, (80,), active_vehicles=(RSUVehicleSummary(
            80, (30,), (30, 90), (90,), 1.5),), tasks=(task,),
            rsu_known_object_ids=(30, 80), rsu_visible_object_ids=(80,),
            rsu_snapshots=(snapshot(30, 80), snapshot(80)),
            receiver_known_observation_steps=((80, 30, 0), (90, 30, 1)),
            last_sent_snapshots=((90, snapshot(30, 80)),),
            uplink_candidates=(UplinkAction(80, 30),),
            downlink_candidates=(DownlinkAction(90, 30),),
            relay_candidates=(RelayAction(80, 90, 30),),
            link_forecasts=((90, 30, forecast),))
        expected = replace(original,
            active_vehicles=(RSUVehicleSummary(2, (1,), (1, 3), (3,), 1.5),),
            tasks=(replace(task, vehicle_id=3),),
            rsu_known_object_ids=(1, 2), rsu_visible_object_ids=(2,),
            rsu_snapshots=(replace(snapshot(30, 80), object_id=1, source_id=2),
                           replace(snapshot(80), object_id=2)),
            receiver_known_observation_steps=((2, 1, 0), (3, 1, 1)),
            last_sent_snapshots=((3, replace(snapshot(30, 80), object_id=1, source_id=2)),),
            uplink_candidates=(UplinkAction(2, 1),),
            downlink_candidates=(DownlinkAction(3, 1),),
            relay_candidates=(RelayAction(2, 3, 1),),
            link_forecasts=((3, 1, replace(forecast, receiver_id=2)),))
        with patch.object(Catalogue, "encode", autospec=True, side_effect=Catalogue.encode) as encode:
            encoded = dynamic.encode(original, config)
        self.assertEqual(encode.call_args.args[1], expected)
        self.assertIs(encode.call_args.args[2], config)
        for name, value in Catalogue((1, 2, 3), True).encode(expected, config).items():
            np.testing.assert_array_equal(encoded[name], value)
        self.assertEqual(original.rsu_snapshots[0].object_id, 30)

    def test_ids_can_first_appear_in_any_public_id_field(self):
        snap = snapshot(90, 80)
        variants = (
            dict(active_vehicles=(summary(90),)),
            dict(active_vehicles=(summary(80, (90,)),)),
            dict(active_vehicles=(replace(summary(80), known_object_ids=(90,)),)),
            dict(active_vehicles=(replace(summary(80), data_plane_object_ids=(90,)),)),
            dict(tasks=(RiskTaskView("T", 90, 1, Vector3(0, 0, 0), None, 7),)),
            dict(rsu_known_object_ids=(90,)), dict(rsu_visible_object_ids=(90,)),
            dict(rsu_snapshots=(snap,)), dict(rsu_snapshots=(snapshot(80, 90),)),
            dict(receiver_known_observation_steps=((90, 80, 0),)),
            dict(receiver_known_observation_steps=((80, 90, 0),)),
            dict(last_sent_snapshots=((90, snapshot(80)),)),
            dict(last_sent_snapshots=((80, snap),)),
            dict(last_sent_snapshots=((80, snapshot(80, 90)),)),
            dict(uplink_candidates=(UplinkAction(90, 80),)),
            dict(uplink_candidates=(UplinkAction(80, 90),)),
            dict(downlink_candidates=(DownlinkAction(90, 80),)),
            dict(downlink_candidates=(DownlinkAction(80, 90),)),
            dict(relay_candidates=(RelayAction(90, 80, 80),)),
            dict(relay_candidates=(RelayAction(80, 90, 80),)),
            dict(relay_candidates=(RelayAction(80, 80, 90),)),
            dict(link_forecasts=((90, 80, LinkForecast(80, 0, (), (), None, False)),)),
            dict(link_forecasts=((80, 90, LinkForecast(80, 0, (), (), None, False)),)),
            dict(link_forecasts=((80, 80, LinkForecast(90, 0, (), (), None, False)),)),
        )
        for changes in variants:
            with self.subTest(changes=changes):
                dynamic = DynamicCatalogue(2, True)
                dynamic.encode(observation(ids=(80,)), replace(self.config, enable_v2v_relay=True))
                dynamic.encode(observation(1, (80,), **changes),
                               replace(self.config, enable_v2v_relay=True))
                self.assertEqual(dynamic.to_action((("D", 0, 2, 1),)).downlinks,
                                 (DownlinkAction(90, 80),))

    def test_action_maps_all_endpoints_and_preserves_rsu_zero(self):
        dynamic = DynamicCatalogue(5, True)
        dynamic.encode(observation(ids=(50, 20, 40, 10, 30)),
                       replace(self.config, enable_v2v_relay=True))
        selected = (("U", 1, 0, 3), ("D", 0, 2, 1), ("R", 4, 5, 2))
        self.assertEqual(dynamic.to_action(selected), RiskSchedulingAction(
            (UplinkAction(10, 30),), (DownlinkAction(20, 10),), (RelayAction(40, 50, 20),)))
        self.assertEqual(dynamic.to_action(()), RiskSchedulingAction())

    def test_relay_selection_uses_remapped_knowledge_and_receiver_task(self):
        dynamic = DynamicCatalogue(4, True)
        config = replace(self.config, enable_v2v_relay=True)
        task = RiskTaskView("receiver-90", 90, 999, Vector3(0, 0, 0), None, 5)
        obs = observation(2, (80, 90), tasks=(task,),
            receiver_known_observation_steps=((80, 30, 2), (90, 30, 0)),
            relay_candidates=(RelayAction(80, 90, 30),))
        encoded = dynamic.encode(obs, config)
        selected = (("R", 2, 3, 1),)
        dynamic.validate_selection(encoded, selected)
        self.assertEqual(dynamic.to_action(selected).relays, (RelayAction(80, 90, 30),))
        self.assertFalse(encoded["nodes"][3].any())
        stale = dynamic.encode(replace(obs, receiver_known_observation_steps=(
            (80, 30, 0), (90, 30, 0))), config)
        with self.assertRaises(ValueError):
            dynamic.validate_selection(stale, selected)

    def test_invalid_or_unbound_selection_is_rejected(self):
        dynamic = DynamicCatalogue(4, False)
        dynamic.encode(observation(), self.config)
        for selected in (
            (("U", 3, 0, 1),), (("U", 1, 0, 4),), (("D", 0, 4, 1),),
            (("U", 5, 0, 1),), (("U", -1, 0, 1),), (("U", 0, 0, 1),),
            (("D", 1, 2, 1),), (("U", 1, 0, 1),), (("X", 1, 0, 2),),
            (("R", 1, 2, 3),), (("U", 1, 0, 2), ("D", 0, 1, 2)),
        ):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                dynamic.to_action(selected)

    def test_failed_encoding_does_not_bind_new_ids(self):
        dynamic = DynamicCatalogue(3, False)
        dynamic.encode(observation(), self.config)
        with self.assertRaises(ValueError):
            dynamic.encode(observation(1, (10,), information_contract="invalid"), self.config)
        with self.assertRaises(ValueError):
            dynamic.to_action((("U", 3, 0, 1),))

    def test_invalid_capacity_or_relay_is_rejected(self):
        for capacity in (0, -1, True, 2.5):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                DynamicCatalogue(capacity, False)
        with self.assertRaises(ValueError):
            DynamicCatalogue(2, 1)

    def test_non_integer_slot_keys_are_rejected(self):
        dynamic = DynamicCatalogue(2, False)
        dynamic.encode(observation(), self.config)
        for selected in ((("U", True, 0, 2),), (("U", 1., 0, 2),),
                         (("D", 0, 2, 1.),), (("D", False, 2, 1),)):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                dynamic.to_action(selected)

    def test_real_environment_and_agent_handle_arrival_and_departure(self):
        import torch
        from skylines_demo.bootstrap import ScenarioRuntime
        from skylines_demo.config import ScenarioConfig
        from skylines_demo.env.risk_comm_env import RiskCommEnv
        from skylines_demo.geometry import BuildingLineOfSight
        from skylines_demo.risk_dreamer.config import DreamerConfig
        from skylines_demo.risk_dreamer.learning import DreamerAgent
        from skylines_demo.types import FrameRecord, VehicleReplay, VehicleSnapshot
        from skylines_demo.wireless import LogDistanceChannelModel

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        scenario = ScenarioConfig.from_dict(dict(
            trajectory_csv="unused.csv", building_csv="unused.csv",
            rsu=dict(x=0., y=0., z=0.),))
        frames = []
        for step, ids in enumerate(((80,), (80, 30), (30,))):
            vehicles = {i: VehicleSnapshot(i, Vector3(5. + j * 5., 0., step),
                                          1., 0., 0., "car") for j, i in enumerate(ids)}
            frames.append(FrameRecord(step, 100 + step, "00:01", "2026-01-01",
                                      step * .3, step * .3, .3, vehicles))
        los = BuildingLineOfSight([])
        runtime = ScenarioRuntime(scenario, VehicleReplay(tuple(frames)), [], los,
                                  LogDistanceChannelModel(scenario.channel, los))
        for relay in (False, True):
            with self.subTest(relay=relay):
                config = replace(self.config, enable_v2v_relay=relay,
                                 vehicle_sensor_fov_deg=360.)
                env = RiskCommEnv(runtime, config)
                dynamic = DynamicCatalogue(3, relay)
                agent = DreamerAgent(DreamerConfig.smoke(), dynamic.catalogue)
                obs = env.reset()
                encoded_steps = []
                while obs is not None:
                    encoded = dynamic.encode(obs, config)
                    encoded_steps.append(encoded)
                    tensors = {k: torch.tensor(v).unsqueeze(0) for k, v in encoded.items()}
                    with torch.no_grad():
                        _, output = agent.observe(tensors, greedy=True)
                    dynamic.validate_selection(encoded, output.selections[0])
                    action = dynamic.to_action(output.selections[0])
                    result = env.step(action)
                    self.assertFalse(result.invalid_action)
                    obs = result.next_observation
                self.assertEqual(len(encoded_steps), 3)
                np.testing.assert_array_equal(encoded_steps[0]["nodes"][:, NODE_ACTIVE], [1, 0, 0])
                np.testing.assert_array_equal(encoded_steps[1]["nodes"][:, NODE_ACTIVE], [1, 1, 0])
                np.testing.assert_array_equal(encoded_steps[2]["nodes"][:, NODE_ACTIVE], [0, 1, 0])
                self.assertEqual(encoded_steps[2]["nodes"][0, 11], 1.)
                self.assertEqual(dynamic.to_action((("U", 2, 0, 1),)).uplinks,
                                 (UplinkAction(30, 80),))


if __name__ == "__main__":
    unittest.main()
