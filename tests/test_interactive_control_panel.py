import math
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import icub_pybullet
import numpy as np
import pybullet as p
import pybullet_data

from icub_pybullet.examples.interactive_control_panel import (
    AsyncVLMWorker,
    DEFAULT_ACTION_MODE,
    DebugButtonGroup,
    DebugTrigger,
    MANUAL_JOINTS_DEG,
    ROBOT_BASE_POSITION,
    RandomBehavior,
    SCENE_HIDDEN_POSITION,
    SCENE_OBJECTS,
    SCENE_POSITIONS,
    SimVisionController,
    VisionCaptureWorker,
    action_command_targets,
    add_vision_scene,
    behavior_targets,
    compose_joint_targets,
    hold_current_pose,
    joint_limits,
    joint_name_map,
    load_ground_plane,
    parse_args,
    pan_camera_state,
    read_values,
    reset_pose,
    set_vision_scene,
)
from icub_pybullet.examples.vision_action_pipeline import (
    ActionGenerator,
    FramePacket,
    OpenCVOrganizer,
    OpenCVRecognizer,
    Recognition,
    RobotCommand,
)


class ControlLogicTests(unittest.TestCase):
    def test_official_full_model_and_preview_are_defaults(self) -> None:
        with patch.object(sys, "argv", ["interactive_control_panel.py"]):
            args = parse_args()
        self.assertEqual(args.urdf, "full")
        self.assertTrue(args.show_sensor_camera)
        self.assertTrue(args.real_time)
        self.assertEqual(DEFAULT_ACTION_MODE, 3)
        self.assertEqual(args.mouse_move_sensitivity, 0.4)
        self.assertEqual(args.mouse_wheel_sensitivity, 0.03)

    def test_debug_controls_keep_previous_values_when_gui_parameters_are_unavailable(self) -> None:
        client_id = p.connect(p.DIRECT)
        try:
            buttons = DebugButtonGroup("test", {0: "off", 1: "on"}, 1)
            trigger = DebugTrigger("test trigger")
            self.assertEqual(buttons.update(), 1)
            self.assertFalse(trigger.fired())
            self.assertEqual(read_values({"value": -1}, {"value": 2.5}), {"value": 2.5})
        finally:
            p.disconnect(client_id)

    def test_trackpad_pan_moves_only_camera_target(self) -> None:
        camera = {
            "distance": 2.0,
            "yaw": 0.0,
            "pitch": 0.0,
            "target_x": 0.0,
            "target_y": 0.0,
            "target_z": 0.0,
            "follow_head": 0.0,
        }
        moved = pan_camera_state(camera, 100.0, -50.0, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        self.assertEqual(moved["distance"], camera["distance"])
        self.assertNotEqual(moved["target_y"], camera["target_y"])
        self.assertNotEqual(moved["target_z"], camera["target_z"])

    def test_every_behavior_mode_returns_finite_targets(self) -> None:
        random_behavior = RandomBehavior(7)
        for mode in range(6):
            targets = behavior_targets(mode, 1.25, 1.0, 0.5, MANUAL_JOINTS_DEG, random_behavior)
            self.assertTrue(targets)
            self.assertTrue(all(math.isfinite(value) for value in targets.values()))

    def test_vision_action_overrides_only_its_owned_joints(self) -> None:
        command = RobotCommand(neck_yaw=0.4, r_elbow=1.2)
        reactive = action_command_targets(command, "reactive")
        social = action_command_targets(command, "social")
        self.assertIn("neck_yaw", reactive)
        self.assertNotIn("r_elbow", reactive)
        self.assertEqual(social["r_elbow"], 1.2)

        combined = compose_joint_targets({"neck_yaw": 0.0, "r_elbow": 0.5}, reactive)
        self.assertEqual(combined["neck_yaw"], 0.4)
        self.assertEqual(combined["r_elbow"], 0.5)

    def test_synthetic_depth_reaches_recognition_and_close_object_action(self) -> None:
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[30:70, 35:75] = (0, 0, 255)
        depth = np.full((100, 100), 5.0, dtype=np.float32)
        depth[30:70, 35:75] = 0.42
        info = OpenCVOrganizer().organize(FramePacket(frame_bgr=frame, depth_m=depth, source="synthetic"))
        recognition = OpenCVRecognizer().recognize(info)

        self.assertEqual(recognition.label, "red_object")
        self.assertAlmostEqual(recognition.distance_m, 0.42, places=2)
        self.assertIn("0.42 m", recognition.summary)

        recognition.distance_m = 0.20
        command = ActionGenerator("reactive").command(recognition, 0.0)
        self.assertAlmostEqual(command.torso_pitch, math.radians(-8.0))

    def test_scene_table_and_each_object_selection(self) -> None:
        client_id = p.connect(p.DIRECT)
        try:
            bodies = add_vision_scene(client_id)
            for object_mode, visible_names in SCENE_OBJECTS.items():
                set_vision_scene(bodies, 1, object_mode, client_id)
                table_position = p.getBasePositionAndOrientation(bodies["table"], physicsClientId=client_id)[0]
                self.assertEqual(tuple(table_position), tuple(SCENE_POSITIONS["table"]))
                for name in SCENE_OBJECTS[5]:
                    position = p.getBasePositionAndOrientation(bodies[name], physicsClientId=client_id)[0]
                    expected = SCENE_POSITIONS[name] if name in visible_names else SCENE_HIDDEN_POSITION
                    self.assertEqual(tuple(position), tuple(expected))

            set_vision_scene(bodies, 0, 0, client_id)
            table_position = p.getBasePositionAndOrientation(bodies["table"], physicsClientId=client_id)[0]
            self.assertEqual(tuple(table_position), tuple(SCENE_HIDDEN_POSITION))
        finally:
            p.disconnect(client_id)

    def test_full_model_uncommanded_joints_remain_stable(self) -> None:
        client_id = p.connect(p.DIRECT)
        try:
            p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client_id)
            p.setGravity(0.0, 0.0, -9.81, physicsClientId=client_id)
            p.setTimeStep(1.0 / 60.0, physicsClientId=client_id)
            load_ground_plane(client_id)
            urdf = Path(icub_pybullet.__file__).resolve().parent / "iCub" / "full.urdf"
            robot_id = p.loadURDF(
                str(urdf),
                ROBOT_BASE_POSITION,
                useFixedBase=True,
                physicsClientId=client_id,
            )
            joints = joint_name_map(robot_id)
            limits = {name: joint_limits(robot_id, joint_id) for name, joint_id in joints.items()}
            reset_pose(robot_id, joints)
            hold_current_pose(robot_id, joints, limits)

            for _ in range(600):
                p.stepSimulation(physicsClientId=client_id)

            hand_states = [
                p.getJointState(robot_id, joint_id, physicsClientId=client_id)
                for name, joint_id in joints.items()
                if "_hand_" in name
            ]
            self.assertLess(max(abs(math.degrees(state[0])) for state in hand_states), 1.0)
            self.assertLess(max(abs(math.degrees(state[1])) for state in hand_states), 1.5)
        finally:
            p.disconnect(client_id)

    def test_vlm_worker_does_not_block_control_thread(self) -> None:
        def slow_runner(_mode_id, _packet, _local):
            time.sleep(0.15)
            return Recognition("test", 1.0, 0.0, 0.0, "look_at", "vlm_local", "ok")

        worker = AsyncVLMWorker(slow_runner, "vlm_local")
        packet = FramePacket(frame_bgr=None, source="test")
        started = time.perf_counter()
        self.assertTrue(worker.submit((1, 2, 3), 1, packet, Recognition()))
        self.assertLess(time.perf_counter() - started, 0.05)

        result = None
        deadline = time.perf_counter() + 1.0
        while result is None and time.perf_counter() < deadline:
            result = worker.poll()
            time.sleep(0.01)
        self.assertIsNotNone(result)
        self.assertEqual(result[1].label, "test")
        worker.close()

    def test_random_mode_invalidates_pending_perception(self) -> None:
        class OrganizerStub:
            def __init__(self) -> None:
                self.reset_count = 0

            def reset(self) -> None:
                self.reset_count += 1

        controller = SimVisionController.__new__(SimVisionController)
        controller.current_source_mode = 0
        controller.current_recognizer_mode = 0
        controller.current_action_mode = 1
        controller.current_preview_mode = 0
        controller.current_scene = (1, 1)
        controller.vision_active = True
        controller.vlm_generation = 3
        controller.vlm_frame_counter = 10
        controller.last_vlm = Recognition("old_vlm", 1.0)
        controller.last_local = Recognition("old_local", 1.0)
        controller.last_recognition = Recognition("old_result", 1.0)
        controller.organizer = OrganizerStub()
        controller.vlm_workers = {}
        controller.capture_worker = None
        controller.active_action_targets = {"neck_yaw": 0.5}
        controller.last_packet = None

        result = controller.update(0, {}, 0.0, 0, vision_enabled=False, poll_controls=False)
        self.assertEqual(result, "off (random mode)")
        self.assertEqual(controller.vlm_generation, 4)
        self.assertEqual(controller.organizer.reset_count, 1)
        self.assertEqual(controller.active_action_targets, {})

        controller.update(0, {}, 0.1, 1, vision_enabled=False, poll_controls=False)
        self.assertEqual(controller.vlm_generation, 4)
        self.assertEqual(controller.organizer.reset_count, 1)

        controller.update(0, {}, 0.2, 2, vision_enabled=True, poll_controls=False)
        self.assertEqual(controller.vlm_generation, 5)
        self.assertEqual(controller.organizer.reset_count, 2)
        self.assertEqual(controller.last_recognition.label, "nothing")

    def test_synthetic_worker_applies_scene_switches(self) -> None:
        worker = VisionCaptureWorker(160, 120)
        pose = ([0.0, 0.0, 1.0], [-1.0, 0.0, 0.72], [0.0, 0.0, 1.0])

        def capture(table: int, objects: int):
            deadline = time.perf_counter() + 3.0
            while time.perf_counter() < deadline:
                worker.request("synthetic", False, 0, pose, table, objects)
                packet = worker.latest("synthetic")
                if packet is not None:
                    return packet
                time.sleep(0.02)
            self.fail(f"synthetic capture timed out for table={table}, objects={objects}")

        try:
            furnished = capture(1, 1)
            empty = capture(0, 0)
            self.assertIsNotNone(furnished.depth_m)
            self.assertEqual(furnished.depth_m.shape, furnished.frame_bgr.shape[:2])
            self.assertTrue(np.isfinite(furnished.depth_m).all())
            self.assertGreater(np.count_nonzero(furnished.depth_m < 4.95), 0)
            difference = abs(furnished.frame_bgr.astype(float) - empty.frame_bgr.astype(float)).mean()
            self.assertGreater(difference, 2.0)
            empty_info = OpenCVOrganizer().organize(empty)
            self.assertEqual(empty_info.color_blobs, [])
        finally:
            worker.close()


if __name__ == "__main__":
    unittest.main()
