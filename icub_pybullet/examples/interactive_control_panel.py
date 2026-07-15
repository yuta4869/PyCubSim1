"""
Interactive PyBullet control panel for the official pyCub iCub model.

This script uses the icub_pybullet package assets, but keeps the controls in
PyBullet debug sliders so camera framing and robot behavior can be adjusted
while the simulation is running.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import queue
import random
import sys
import threading
import time
from pathlib import Path

import icub_pybullet
import numpy as np
import pybullet as p
import pybullet_data

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from vision_action_pipeline import (
    ActionGenerator,
    FramePacket,
    OllamaVLMRecognizer,
    OpenAIVLMRecognizer,
    OpenCVOrganizer,
    OpenCVRecognizer,
    Recognition,
    combine_recognition,
    ensure_ollama_running,
)


DEFAULT_UPDATE_HZ = 60.0
VISION_RGB_WINDOW = "iCub vision RGB"
VISION_DEPTH_WINDOW = "iCub vision depth"
ROBOT_BASE_POSITION = [0.0, 0.0, 0.65]
DEFAULT_ACTION_MODE = 3
GROUND_COLOR = [0.78, 0.80, 0.82, 1.0]


CAMERA_DEFAULTS = {
    "distance": 1.4,
    "yaw": -90.0,
    "pitch": -8.0,
    "target_x": -0.3,
    "target_y": 0.0,
    "target_z": 0.56,
    "follow_head": 0.0,
}


MANUAL_JOINTS_DEG = {
    "torso_pitch": 0.0,
    "torso_roll": 0.0,
    "torso_yaw": 0.0,
    "neck_pitch": 0.0,
    "neck_roll": 0.0,
    "neck_yaw": 0.0,
    "eyes_tilt": -28.0,
    "r_shoulder_pitch": -35.0,
    "r_shoulder_roll": 32.0,
    "r_shoulder_yaw": 4.0,
    "r_elbow": 58.0,
    "r_wrist_prosup": 0.0,
    "r_wrist_pitch": 0.0,
    "r_wrist_yaw": 0.0,
    "l_shoulder_pitch": -35.0,
    "l_shoulder_roll": 32.0,
    "l_shoulder_yaw": -4.0,
    "l_elbow": 58.0,
    "l_wrist_prosup": 0.0,
    "l_wrist_pitch": 0.0,
    "l_wrist_yaw": 0.0,
}


BEHAVIOR_LABELS = {
    0: "manual sliders",
    1: "idle breathing",
    2: "look around",
    3: "arm wave",
    4: "whole body tilt",
    5: "random autonomous",
}

SCENE_TABLE_LABELS = {
    0: "off",
    1: "on",
}

SCENE_OBJECT_LABELS = {
    0: "none",
    1: "red ball",
    2: "red cube",
    3: "green cube",
    4: "blue cube",
    5: "all objects",
}

SCENE_OBJECTS = {
    0: set(),
    1: {"red_ball"},
    2: {"red_cube"},
    3: {"green_cube"},
    4: {"blue_cube"},
    5: {"red_ball", "red_cube", "green_cube", "blue_cube"},
}

SCENE_POSITIONS = {
    "table": [-0.6, -0.4, 0.425],
    "red_ball": [-0.35, 0.0, 0.55],
    "red_cube": [-0.35, -0.25, 0.575],
    "green_cube": [-0.35, 0.14, 0.575],
    "blue_cube": [-0.35, 0.28, 0.575],
}
SCENE_HIDDEN_POSITION = [0.0, 0.0, -10.0]

SMOKE_SWITCH_STATES = [
    (0, 2, 0, 0, 1, 1, 1),
    (1, 2, 1, 1, 1, 1, 5),
    (2, 2, 3, 2, 0, 0, 3),
    (3, 0, 0, 3, 1, 1, 4),
    (4, 1, 0, 1, 1, 1, 2),
    (5, 2, 4, 2, 1, 0, 0),
    (0, 2, 2, 3, 1, 1, 1),
    (2, 2, 3, 0, 1, 1, 5),
]


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def joint_name_map(robot_id: int) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for joint_id in range(p.getNumJoints(robot_id)):
        name = p.getJointInfo(robot_id, joint_id)[1].decode("utf-8")
        mapping[name] = joint_id
    return mapping


def link_name_map(robot_id: int) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for joint_id in range(p.getNumJoints(robot_id)):
        name = p.getJointInfo(robot_id, joint_id)[12].decode("utf-8")
        mapping[name] = joint_id
    return mapping


def joint_limits(robot_id: int, joint_id: int) -> tuple[float, float]:
    info = p.getJointInfo(robot_id, joint_id)
    lower = float(info[8])
    upper = float(info[9])
    if lower > upper:
        return -math.pi, math.pi
    return lower, upper


def apply_joint_targets(
    robot_id: int,
    joints: dict[str, int],
    limits: dict[str, tuple[float, float]],
    targets: dict[str, float],
    velocity: float,
    force: float = 35.0,
) -> None:
    names = [name for name in targets if name in joints]
    if not names:
        return
    joint_ids = [joints[name] for name in names]
    positions = [clamp(targets[name], *limits[name]) for name in names]
    position_gain = clamp(0.08 + 0.08 * velocity, 0.08, 0.35)
    p.setJointMotorControlArray(
        robot_id,
        joint_ids,
        p.POSITION_CONTROL,
        targetPositions=positions,
        targetVelocities=[0.0] * len(joint_ids),
        forces=[force] * len(joint_ids),
        positionGains=[position_gain] * len(joint_ids),
        velocityGains=[1.0] * len(joint_ids),
    )


def reset_pose(robot_id: int, joints: dict[str, int]) -> None:
    for joint_id in joints.values():
        if p.getJointInfo(robot_id, joint_id)[2] == p.JOINT_FIXED:
            continue
        p.resetJointState(robot_id, joint_id, 0.0)
    for name, deg in MANUAL_JOINTS_DEG.items():
        joint_id = joints.get(name)
        if joint_id is not None:
            p.resetJointState(robot_id, joint_id, math.radians(deg))


def hold_current_pose(
    robot_id: int,
    joints: dict[str, int],
    limits: dict[str, tuple[float, float]],
) -> None:
    targets = {
        name: p.getJointState(robot_id, joint_id)[0]
        for name, joint_id in joints.items()
        if p.getJointInfo(robot_id, joint_id)[2] != p.JOINT_FIXED
    }
    apply_joint_targets(robot_id, joints, limits, targets, velocity=2.75, force=12.0)


def load_ground_plane(physics_client_id: int = 0) -> int:
    plane_id = p.loadURDF("plane.urdf", physicsClientId=physics_client_id)
    p.changeVisualShape(
        plane_id,
        -1,
        rgbaColor=GROUND_COLOR,
        textureUniqueId=-1,
        physicsClientId=physics_client_id,
    )
    return plane_id


def add_vision_scene(physics_client_id: int = 0) -> dict[str, int]:
    bodies: dict[str, int] = {}

    def add_box(name: str, position: list[float], half_extents: list[float], color: list[float]) -> None:
        collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            physicsClientId=physics_client_id,
        )
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=color,
            physicsClientId=physics_client_id,
        )
        bodies[name] = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=position,
            physicsClientId=physics_client_id,
        )

    table_path = Path(icub_pybullet.__file__).resolve().parent / "other_meshes" / "table" / "table.obj"
    table_scale = [1.0, 1.0, 1.0]
    table_collision = p.createCollisionShape(
        p.GEOM_MESH,
        fileName=str(table_path),
        meshScale=table_scale,
        flags=p.GEOM_FORCE_CONCAVE_TRIMESH,
        physicsClientId=physics_client_id,
    )
    table_visual = p.createVisualShape(
        p.GEOM_MESH,
        fileName=str(table_path),
        meshScale=table_scale,
        rgbaColor=[0.82, 0.48, 0.16, 1.0],
        physicsClientId=physics_client_id,
    )
    bodies["table"] = p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=table_collision,
        baseVisualShapeIndex=table_visual,
        basePosition=SCENE_POSITIONS["table"],
        physicsClientId=physics_client_id,
    )

    ball_collision = p.createCollisionShape(p.GEOM_SPHERE, radius=0.025, physicsClientId=physics_client_id)
    ball_visual = p.createVisualShape(
        p.GEOM_SPHERE,
        radius=0.025,
        rgbaColor=[0.92, 0.04, 0.03, 1.0],
        physicsClientId=physics_client_id,
    )
    bodies["red_ball"] = p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=ball_collision,
        baseVisualShapeIndex=ball_visual,
        basePosition=SCENE_POSITIONS["red_ball"],
        physicsClientId=physics_client_id,
    )

    cube_half_extents = [0.05, 0.05, 0.05]
    add_box("red_cube", SCENE_POSITIONS["red_cube"], cube_half_extents, [0.9, 0.08, 0.06, 1.0])
    add_box("green_cube", SCENE_POSITIONS["green_cube"], cube_half_extents, [0.08, 0.75, 0.16, 1.0])
    add_box("blue_cube", SCENE_POSITIONS["blue_cube"], cube_half_extents, [0.05, 0.18, 0.9, 1.0])
    return bodies


def set_vision_scene(
    bodies: dict[str, int],
    table_mode: int,
    object_mode: int,
    physics_client_id: int = 0,
) -> None:
    visible_objects = SCENE_OBJECTS.get(object_mode, set())
    for name, body_id in bodies.items():
        visible = table_mode == 1 if name == "table" else name in visible_objects
        position = SCENE_POSITIONS[name] if visible else SCENE_HIDDEN_POSITION
        p.resetBasePositionAndOrientation(
            body_id,
            position,
            [0.0, 0.0, 0.0, 1.0],
            physicsClientId=physics_client_id,
        )


def read_debug_parameter(parameter_id: int, fallback: float) -> float:
    if parameter_id < 0:
        return float(fallback)
    try:
        return float(p.readUserDebugParameter(parameter_id))
    except p.error:
        return float(fallback)


def remove_debug_item(item_id: int) -> None:
    if item_id < 0:
        return
    try:
        p.removeUserDebugItem(item_id)
    except p.error:
        pass


def add_camera_controls() -> dict[str, int]:
    return {
        "distance": p.addUserDebugParameter("camera distance", 0.6, 5.0, CAMERA_DEFAULTS["distance"]),
        "yaw": p.addUserDebugParameter("camera yaw deg", -180.0, 180.0, CAMERA_DEFAULTS["yaw"]),
        "pitch": p.addUserDebugParameter("camera pitch deg", -89.0, 15.0, CAMERA_DEFAULTS["pitch"]),
        "target_x": p.addUserDebugParameter("camera target x", -2.0, 2.0, CAMERA_DEFAULTS["target_x"]),
        "target_y": p.addUserDebugParameter("camera target y", -2.0, 2.0, CAMERA_DEFAULTS["target_y"]),
        "target_z": p.addUserDebugParameter("camera target z", 0.0, 2.0, CAMERA_DEFAULTS["target_z"]),
        "follow_head": p.addUserDebugParameter("camera follow head 0/1", 0.0, 1.0, CAMERA_DEFAULTS["follow_head"]),
    }


class DebugButtonGroup:
    def __init__(self, title: str, labels: dict[int, str], initial: int) -> None:
        self.selected = int(clamp(initial, min(labels), max(labels)))
        self.button_ids = {
            value: p.addUserDebugParameter(f"{title}: {label}", 1.0, 0.0, 0.0)
            for value, label in labels.items()
        }
        self.last_values = {
            value: read_debug_parameter(button_id, 0.0)
            for value, button_id in self.button_ids.items()
        }

    def update(self) -> int:
        for value, button_id in self.button_ids.items():
            current = read_debug_parameter(button_id, self.last_values[value])
            if current != self.last_values[value]:
                self.selected = value
                self.last_values[value] = current
        return self.selected


class DebugTrigger:
    def __init__(self, label: str) -> None:
        self.button_id = p.addUserDebugParameter(label, 1.0, 0.0, 0.0)
        self.last_value = read_debug_parameter(self.button_id, 0.0)

    def fired(self) -> bool:
        current = read_debug_parameter(self.button_id, self.last_value)
        changed = current != self.last_value
        self.last_value = current
        return changed


def add_behavior_controls() -> dict[str, int]:
    return {
        "speed": p.addUserDebugParameter("behavior speed", 0.1, 2.5, 1.0),
        "intensity": p.addUserDebugParameter("behavior intensity", 0.0, 1.0, 0.4),
        "base_tilt": p.addUserDebugParameter("whole body tilt deg", -60.0, 60.0, 0.0),
    }


def add_joint_controls(robot_id: int, joints: dict[str, int]) -> dict[str, int]:
    sliders: dict[str, int] = {}
    for name, default_deg in MANUAL_JOINTS_DEG.items():
        joint_id = joints.get(name)
        if joint_id is None:
            continue
        lower, upper = joint_limits(robot_id, joint_id)
        sliders[name] = p.addUserDebugParameter(
            f"joint {name} deg",
            math.degrees(lower),
            math.degrees(upper),
            default_deg,
        )
    return sliders


def read_values(sliders: dict[str, int], previous: dict[str, float]) -> dict[str, float]:
    return {
        name: read_debug_parameter(slider_id, previous.get(name, 0.0))
        for name, slider_id in sliders.items()
    }


def values_changed(previous: dict[str, float], current: dict[str, float], tolerance: float = 1e-4) -> bool:
    return any(abs(current[name] - previous.get(name, current[name])) > tolerance for name in current)


def apply_camera(robot_id: int, joints: dict[str, int], camera: dict[str, float]) -> None:
    target = [camera["target_x"], camera["target_y"], camera["target_z"]]
    if camera["follow_head"] >= 0.5 and "neck_yaw" in joints:
        head_state = p.getLinkState(robot_id, joints["neck_yaw"])
        target = [head_state[0][0], head_state[0][1], head_state[0][2]]
    p.resetDebugVisualizerCamera(
        cameraDistance=camera["distance"],
        cameraYaw=camera["yaw"],
        cameraPitch=camera["pitch"],
        cameraTargetPosition=target,
    )


def debug_camera_state(fallback: dict[str, float]) -> dict[str, float]:
    camera = dict(fallback)
    try:
        debug_camera = p.getDebugVisualizerCamera()
    except p.error:
        return camera
    if len(debug_camera) < 12:
        return camera
    target = debug_camera[11]
    camera.update(
        {
            "distance": float(debug_camera[10]),
            "yaw": float(debug_camera[8]),
            "pitch": float(debug_camera[9]),
            "target_x": float(target[0]),
            "target_y": float(target[1]),
            "target_z": float(target[2]),
        }
    )
    return camera


def pan_camera_state(
    camera: dict[str, float],
    delta_x: float,
    delta_y: float,
    forward: tuple[float, float, float],
    up: tuple[float, float, float],
) -> dict[str, float]:
    forward_vector = np.asarray(forward, dtype=float)
    up_vector = np.asarray(up, dtype=float)
    right_vector = np.cross(forward_vector, up_vector)
    right_norm = float(np.linalg.norm(right_vector))
    up_norm = float(np.linalg.norm(up_vector))
    if right_norm < 1e-8 or up_norm < 1e-8:
        return dict(camera)
    right_vector /= right_norm
    up_vector /= up_norm
    scale = max(0.0005, camera["distance"] * 0.0015)
    shift = -right_vector * delta_x * scale + up_vector * delta_y * scale
    result = dict(camera)
    result["target_x"] += float(shift[0])
    result["target_y"] += float(shift[1])
    result["target_z"] += float(shift[2])
    return result


class PointerCameraController:
    def __init__(self) -> None:
        self.primary_down = False
        self.last_position: tuple[float, float] | None = None

    def update(self, camera: dict[str, float]) -> dict[str, float]:
        try:
            events = p.getMouseEvents()
            keys = p.getKeyboardEvents()
        except p.error:
            return dict(camera)

        shift_down = bool(keys.get(p.B3G_SHIFT, 0) & (p.KEY_IS_DOWN | p.KEY_WAS_TRIGGERED))
        current = debug_camera_state(camera)
        for event in events:
            event_type, mouse_x, mouse_y, button_index, button_state = event
            position = (float(mouse_x), float(mouse_y))
            if event_type == 2 and button_index == 0:
                if button_state & (p.KEY_WAS_TRIGGERED | p.KEY_IS_DOWN):
                    self.primary_down = True
                    self.last_position = position
                if button_state & p.KEY_WAS_RELEASED:
                    self.primary_down = False
                    self.last_position = None
                continue
            if event_type != 1 or not self.primary_down:
                continue
            if self.last_position is not None and shift_down:
                delta_x = position[0] - self.last_position[0]
                delta_y = position[1] - self.last_position[1]
                try:
                    debug_camera = p.getDebugVisualizerCamera()
                    current = pan_camera_state(current, delta_x, delta_y, debug_camera[5], debug_camera[4])
                    p.resetDebugVisualizerCamera(
                        cameraDistance=current["distance"],
                        cameraYaw=current["yaw"],
                        cameraPitch=current["pitch"],
                        cameraTargetPosition=[current["target_x"], current["target_y"], current["target_z"]],
                    )
                except p.error:
                    return current
            self.last_position = position
        return debug_camera_state(current)


def rotation_matrix(quat: tuple[float, float, float, float]) -> np.ndarray:
    return np.array(p.getMatrixFromQuaternion(quat), dtype=float).reshape(3, 3)


def sensor_pose(
    robot_id: int,
    links: dict[str, int],
    preferred_eye: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    link_id = links.get(f"{preferred_eye}_pupil")
    local_forward = np.array([0.0, 0.0, 1.0])
    local_up = np.array([0.0, -1.0, 0.0])
    local_offset = np.array([0.0, 0.0, 0.04])

    if link_id is None:
        link_id = links.get("head")
        local_up = np.array([0.0, 1.0, 0.0])
        local_offset = np.array([0.0, 0.0, 0.10])

    if link_id is None:
        base_pos, base_orn = p.getBasePositionAndOrientation(robot_id)
        center = np.array(base_pos, dtype=float) + np.array([0.0, 0.0, 1.2])
        rot = rotation_matrix(base_orn)
    else:
        link_state = p.getLinkState(robot_id, link_id, computeForwardKinematics=True)
        center = np.array(link_state[4], dtype=float)
        rot = rotation_matrix(link_state[5])

    eye = center + rot @ local_offset
    forward = rot @ local_forward
    up = rot @ local_up
    return eye, eye + forward, up


def depth_colormap(depth_m: np.ndarray, near: float = 0.02, far: float = 5.0) -> np.ndarray:
    import cv2

    valid = np.isfinite(depth_m) & (depth_m > near) & (depth_m < far * 0.995)
    if np.any(valid):
        low = max(near, float(np.percentile(depth_m[valid], 2.0)))
        high = min(far, float(np.percentile(depth_m[valid], 98.0)))
        if high - low < 0.05:
            high = min(far, low + 0.5)
    else:
        low, high = near, far

    normalized = np.clip((depth_m - low) / max(1e-6, high - low), 0.0, 1.0)
    gray = (255.0 * (1.0 - normalized)).astype(np.uint8)
    colored = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    colored[~np.isfinite(depth_m)] = 0
    cv2.putText(
        colored,
        f"depth {low:.2f}-{high:.2f} m",
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return colored


def camera_worker_main(shared_state, width: int, height: int) -> None:
    import cv2

    (
        stop_flag,
        command_sequence,
        command_source,
        command_preview,
        command_camera_index,
        command_pose,
        command_scene_table,
        command_scene_objects,
        result_sequence,
        result_source,
        result_scene_table,
        result_scene_objects,
        result_has_depth,
        result_length,
        result_error_length,
        result_buffer,
        result_depth_buffer,
        result_error_buffer,
    ) = shared_state
    client_id = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client_id)
    load_ground_plane(client_id)
    scene_bodies = add_vision_scene(client_id)
    last_scene_selection = (-1, -1)
    webcam = None
    webcam_index = -1
    webcam_retry_after_s = 0.0
    rgb_open = False
    depth_open = False
    last_command_sequence = -1

    result_bytes = np.frombuffer(result_buffer, dtype=np.uint8)
    result_depth = np.frombuffer(result_depth_buffer, dtype=np.float32)
    error_bytes = np.frombuffer(result_error_buffer, dtype=np.uint8)

    def publish_error(source: int, message: str) -> None:
        result_sequence.value += 1
        encoded = message.encode("utf-8", errors="replace")[: len(error_bytes)]
        error_bytes[:] = 0
        if encoded:
            error_bytes[: len(encoded)] = np.frombuffer(encoded, dtype=np.uint8)
        result_source.value = source
        result_scene_table.value = scene_selection[0]
        result_scene_objects.value = scene_selection[1]
        result_has_depth.value = 0
        result_length.value = 0
        result_error_length.value = len(encoded)
        result_sequence.value += 1

    def publish_frame(source: int, frame_bgr: np.ndarray, depth_m: np.ndarray | None) -> None:
        ok, encoded = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            publish_error(source, "Could not encode camera frame.")
            return
        flattened = encoded.reshape(-1)
        if flattened.size > result_bytes.size:
            publish_error(source, "Encoded camera frame exceeded the shared buffer.")
            return
        depth_flat = None if depth_m is None else np.asarray(depth_m, dtype=np.float32).reshape(-1)
        if depth_flat is not None and depth_flat.size != result_depth.size:
            publish_error(source, "Synthetic depth dimensions did not match the camera frame.")
            return
        result_sequence.value += 1
        result_bytes[: flattened.size] = flattened
        if depth_flat is not None:
            result_depth[:] = depth_flat
        result_source.value = source
        result_scene_table.value = scene_selection[0]
        result_scene_objects.value = scene_selection[1]
        result_has_depth.value = int(depth_flat is not None)
        result_length.value = int(flattened.size)
        result_error_length.value = 0
        result_sequence.value += 1

    def close_window(name: str, is_open: bool) -> bool:
        if not is_open:
            return False
        try:
            cv2.destroyWindow(name)
        except Exception:
            pass
        return False

    try:
        while not stop_flag.value:
            sequence = command_sequence.value
            if sequence == last_command_sequence or sequence % 2 == 1:
                time.sleep(0.005)
                continue
            source_code = command_source.value
            show_preview = bool(command_preview.value)
            scene_selection = (command_scene_table.value, command_scene_objects.value)
            camera_index = command_camera_index.value
            pose = list(command_pose)
            if command_sequence.value != sequence:
                continue
            last_command_sequence = sequence
            if scene_selection != last_scene_selection:
                set_vision_scene(scene_bodies, *scene_selection, physics_client_id=client_id)
                last_scene_selection = scene_selection

            if source_code == 0:
                if webcam is not None:
                    webcam.release()
                    webcam = None
                rgb_open = close_window(VISION_RGB_WINDOW, rgb_open)
                depth_open = close_window(VISION_DEPTH_WINDOW, depth_open)
                continue
            if not show_preview:
                rgb_open = close_window(VISION_RGB_WINDOW, rgb_open)
                depth_open = close_window(VISION_DEPTH_WINDOW, depth_open)

            frame_bgr = None
            depth_m = None
            error = ""

            if source_code == 1:
                if webcam_index != camera_index and webcam is not None:
                    webcam.release()
                    webcam = None
                webcam_index = camera_index
                now = time.monotonic()
                if webcam is None and now >= webcam_retry_after_s:
                    if sys.platform == "darwin":
                        webcam = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
                    else:
                        webcam = cv2.VideoCapture(camera_index)
                    if not webcam.isOpened() and sys.platform == "darwin":
                        webcam.release()
                        webcam = cv2.VideoCapture(camera_index)
                    webcam.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                    webcam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    if not webcam.isOpened():
                        webcam.release()
                        webcam = None
                        webcam_retry_after_s = now + 3.0
                if webcam is None:
                    error = f"Webcam {camera_index} unavailable. Check macOS Privacy > Camera permission."
                else:
                    ok, frame_bgr = webcam.read()
                    if not ok:
                        error = f"Webcam {camera_index} opened but returned no frame."
                    elif frame_bgr.shape[1] != width or frame_bgr.shape[0] != height:
                        frame_bgr = cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_AREA)
            else:
                if webcam is not None:
                    webcam.release()
                    webcam = None
                eye = pose[0:3]
                target = pose[3:6]
                up = pose[6:9]
                view = p.computeViewMatrix(eye, target, up)
                projection = p.computeProjectionMatrixFOV(
                    fov=70.0,
                    aspect=float(width) / float(height),
                    nearVal=0.02,
                    farVal=5.0,
                )
                _, _, rgba, depth, _ = p.getCameraImage(
                    width,
                    height,
                    viewMatrix=view,
                    projectionMatrix=projection,
                    renderer=p.ER_TINY_RENDERER,
                    physicsClientId=client_id,
                )
                rgb = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
                frame_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                depth_buffer = np.asarray(depth, dtype=np.float32).reshape(height, width)
                depth_m = 5.0 * 0.02 / (5.0 - (5.0 - 0.02) * depth_buffer)

            if show_preview:
                if frame_bgr is not None:
                    cv2.imshow(VISION_RGB_WINDOW, frame_bgr)
                    rgb_open = True
                else:
                    message = np.full((max(180, height), max(320, width), 3), 28, dtype=np.uint8)
                    cv2.putText(
                        message,
                        "Camera preview unavailable",
                        (18, 42),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (80, 180, 255),
                        2,
                    )
                    cv2.putText(
                        message,
                        error[:80],
                        (18, 78),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (235, 235, 235),
                        1,
                    )
                    cv2.imshow(VISION_RGB_WINDOW, message)
                    rgb_open = True
                if depth_m is not None:
                    cv2.imshow(VISION_DEPTH_WINDOW, depth_colormap(depth_m))
                    depth_open = True
                else:
                    depth_open = close_window(VISION_DEPTH_WINDOW, depth_open)
                cv2.waitKey(1)
            else:
                rgb_open = close_window(VISION_RGB_WINDOW, rgb_open)
                depth_open = close_window(VISION_DEPTH_WINDOW, depth_open)

            if frame_bgr is None:
                publish_error(source_code, error)
                continue
            publish_frame(source_code, frame_bgr, depth_m)
    finally:
        if webcam is not None:
            webcam.release()
        cv2.destroyAllWindows()
        if p.isConnected(client_id):
            p.disconnect(client_id)


class VisionCaptureWorker:
    SOURCE_CODES = {"webcam": 1, "synthetic": 2}

    def __init__(self, width: int, height: int) -> None:
        context = mp.get_context("spawn")
        self.stop_flag = context.Value("i", 0, lock=False)
        self.command_sequence = context.Value("q", 0, lock=False)
        self.command_source = context.Value("i", 0, lock=False)
        self.command_preview = context.Value("i", 0, lock=False)
        self.command_camera_index = context.Value("i", 0, lock=False)
        self.command_pose = context.Array("d", 9, lock=False)
        self.command_scene_table = context.Value("i", 1, lock=False)
        self.command_scene_objects = context.Value("i", 1, lock=False)
        self.result_sequence = context.Value("q", 0, lock=False)
        self.result_source = context.Value("i", 0, lock=False)
        self.result_scene_table = context.Value("i", 1, lock=False)
        self.result_scene_objects = context.Value("i", 1, lock=False)
        self.result_has_depth = context.Value("i", 0, lock=False)
        self.result_length = context.Value("i", 0, lock=False)
        self.result_error_length = context.Value("i", 0, lock=False)
        self.result_buffer = context.Array("B", width * height * 3, lock=False)
        self.result_depth_buffer = context.Array("f", width * height, lock=False)
        self.result_error_buffer = context.Array("B", 256, lock=False)
        self.width = width
        self.height = height
        self.shared_state = (
            self.stop_flag,
            self.command_sequence,
            self.command_source,
            self.command_preview,
            self.command_camera_index,
            self.command_pose,
            self.command_scene_table,
            self.command_scene_objects,
            self.result_sequence,
            self.result_source,
            self.result_scene_table,
            self.result_scene_objects,
            self.result_has_depth,
            self.result_length,
            self.result_error_length,
            self.result_buffer,
            self.result_depth_buffer,
            self.result_error_buffer,
        )
        self.process = context.Process(
            target=camera_worker_main,
            args=(self.shared_state, width, height),
            daemon=True,
        )
        self.process.start()
        self.last_result_sequence = 0
        self.last_error = ""

    def request(
        self,
        source: str,
        show_preview: bool,
        camera_index: int,
        pose=None,
        scene_table: int = 1,
        scene_objects: int = 1,
    ) -> None:
        self.command_sequence.value += 1
        self.command_source.value = self.SOURCE_CODES[source]
        self.command_preview.value = int(show_preview)
        self.command_camera_index.value = camera_index
        self.command_scene_table.value = scene_table
        self.command_scene_objects.value = scene_objects
        if pose is not None:
            flattened_pose = [coordinate for vector in pose for coordinate in vector]
            self.command_pose[:] = flattened_pose
        self.command_sequence.value += 1

    def hide(self) -> None:
        self.command_sequence.value += 1
        self.command_preview.value = 0
        self.command_sequence.value += 1

    def turn_off(self) -> None:
        self.command_sequence.value += 1
        self.command_source.value = 0
        self.command_preview.value = 0
        self.command_sequence.value += 1

    def latest(self, expected_source: str, expected_scene: tuple[int, int] | None = None) -> FramePacket | None:
        import cv2

        sequence = self.result_sequence.value
        if sequence == self.last_result_sequence or sequence % 2 == 1:
            return None
        expected_code = self.SOURCE_CODES[expected_source]
        if self.result_source.value != expected_code:
            self.last_result_sequence = sequence
            return None
        if expected_scene is not None and (
            self.result_scene_table.value,
            self.result_scene_objects.value,
        ) != expected_scene:
            self.last_result_sequence = sequence
            return None
        error_length = self.result_error_length.value
        if error_length > 0:
            error_view = np.frombuffer(self.result_error_buffer, dtype=np.uint8, count=error_length)
            error_message = error_view.tobytes().decode("utf-8", errors="replace")
            if self.result_sequence.value != sequence:
                return None
            self.last_result_sequence = sequence
            self.last_error = error_message
            return None
        length = self.result_length.value
        if length <= 0:
            return None
        has_depth = bool(self.result_has_depth.value)
        encoded = np.frombuffer(self.result_buffer, dtype=np.uint8, count=length).copy()
        depth_m = None
        if has_depth:
            depth_m = np.frombuffer(self.result_depth_buffer, dtype=np.float32).copy().reshape(self.height, self.width)
        if self.result_sequence.value != sequence:
            return None
        self.last_result_sequence = sequence
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            return None
        self.last_error = ""
        return FramePacket(frame_bgr=frame, depth_m=depth_m, timestamp_s=time.time(), source=expected_source)

    def close(self) -> None:
        self.stop_flag.value = 1
        self.process.join(timeout=2.0)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1.0)


def action_command_targets(command, action_model: str) -> dict[str, float]:
    targets = {
        "neck_yaw": command.neck_yaw,
        "neck_pitch": command.neck_pitch,
        "neck_roll": command.neck_roll,
        "torso_pitch": command.torso_pitch,
    }
    if action_model in {"social", "reach"}:
        targets.update(
            {
                "r_shoulder_pitch": command.r_shoulder_pitch,
                "r_shoulder_roll": command.r_shoulder_roll,
                "r_elbow": command.r_elbow,
                "l_shoulder_pitch": command.l_shoulder_pitch,
                "l_shoulder_roll": command.l_shoulder_roll,
                "l_elbow": command.l_elbow,
            }
        )
    return targets


def compose_joint_targets(
    behavior: dict[str, float],
    vision_action: dict[str, float],
) -> dict[str, float]:
    targets = dict(behavior)
    targets.update(vision_action)
    return targets


class AsyncVLMWorker:
    def __init__(self, runner, error_source: str) -> None:
        self.runner = runner
        self.error_source = error_source
        self.requests: queue.Queue = queue.Queue(maxsize=1)
        self.results: queue.SimpleQueue = queue.SimpleQueue()
        self.busy = False
        self.thread = threading.Thread(target=self._run, name=f"pycub-{error_source}", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            job = self.requests.get()
            if job is None:
                return
            context, mode_id, packet, local = job
            try:
                recognition = self.runner(mode_id, packet, local)
            except Exception as exc:
                recognition = Recognition(
                    f"{self.error_source}_error",
                    0.0,
                    None,
                    None,
                    "idle",
                    self.error_source,
                    str(exc),
                )
            self.results.put((context, recognition))

    def submit(self, context, mode_id: int, packet: FramePacket, local: Recognition) -> bool:
        if self.busy:
            return False
        self.busy = True
        self.requests.put_nowait((context, mode_id, packet, local))
        return True

    def poll(self):
        try:
            result = self.results.get_nowait()
        except queue.Empty:
            return None
        self.busy = False
        return result

    def close(self) -> None:
        if not self.busy:
            try:
                self.requests.put_nowait(None)
            except queue.Full:
                pass


class SimVisionController:
    SOURCE_LABELS = {
        0: "vision off",
        1: "webcam",
        2: "synthetic eye",
    }
    RECOGNIZER_LABELS = {
        0: "opencv",
        1: "local VLM",
        2: "API VLM",
        3: "hybrid local",
        4: "hybrid API",
    }
    ACTION_LABELS = {
        0: "reactive",
        1: "social",
        2: "reach",
        3: "none",
    }
    PREVIEW_LABELS = {
        0: "off",
        1: "on",
    }

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        initial_source = 2 if args.show_sensor_camera else 0
        self.source_buttons = DebugButtonGroup("vision source", self.SOURCE_LABELS, initial_source)
        self.recognizer_buttons = DebugButtonGroup("vision recognizer", self.RECOGNIZER_LABELS, 0)
        self.action_buttons = DebugButtonGroup("vision action", self.ACTION_LABELS, DEFAULT_ACTION_MODE)
        self.preview_buttons = DebugButtonGroup("vision preview", self.PREVIEW_LABELS, int(args.show_vision_debug))
        self.capture_worker = None
        self.organizer = OpenCVOrganizer()
        self.opencv_recognizer = OpenCVRecognizer()
        self.local_vlm = None
        self.api_vlm = None
        self.vlm_workers: dict[str, AsyncVLMWorker] = {}
        self.vlm_generation = 0
        self.vlm_frame_counter = 0
        self.last_vlm = Recognition("nothing", 0.0, None, None, "idle", "none", "not called yet")
        self.last_local = Recognition("nothing", 0.0, None, None, "idle", "none", "not called yet")
        self.reported_vlm_errors: set[tuple[str, str]] = set()
        self.last_recognition = Recognition("nothing", 0.0, None, None, "idle", "none", "")
        self.last_packet = None
        self.current_source_mode = 0
        self.current_recognizer_mode = 0
        self.current_action_mode = DEFAULT_ACTION_MODE
        self.current_preview_mode = int(args.show_vision_debug)
        self.current_scene = (1, 1)
        self.vision_active = True
        self.active_action_targets: dict[str, float] = {}
        self.action_generators = {
            value: ActionGenerator(self._action_model(value), seed=args.random_seed)
            for value in self.ACTION_LABELS
        }

    def close(self) -> None:
        if self.capture_worker is not None:
            self.capture_worker.close()
            self.capture_worker = None
        for worker in self.vlm_workers.values():
            worker.close()

    def _worker(self) -> VisionCaptureWorker:
        if self.capture_worker is None:
            self.capture_worker = VisionCaptureWorker(self.args.vision_width, self.args.vision_height)
        return self.capture_worker

    def clear_action(self) -> None:
        self.active_action_targets = {}

    def action_targets(self) -> dict[str, float]:
        return dict(self.active_action_targets)

    def _set_action(self, rec: Recognition, action_mode_id: int, t_s: float) -> None:
        action_model = self._action_model(action_mode_id)
        if action_model == "none" or rec.confidence <= 0.0 or rec.label.endswith("_error") or rec.label == "nothing":
            self.clear_action()
            return
        command = self.action_generators[action_mode_id].command(rec, t_s)
        self.active_action_targets = action_command_targets(command, action_model)

    def _recognizer_mode(self, value: int) -> str:
        return {
            0: "opencv",
            1: "vlm",
            2: "vlm",
            3: "hybrid",
            4: "hybrid",
        }.get(value, "opencv")

    def _vlm_for(self, value: int):
        if value in {1, 3}:
            if self.local_vlm is None:
                ensure_ollama_running(self.args.ollama_url, self.args.ollama_auto_start)
                self.local_vlm = OllamaVLMRecognizer(
                    self.args.local_vlm_model,
                    1,
                    True,
                    self.args.ollama_url,
                )
            return self.local_vlm
        if value in {2, 4}:
            if self.api_vlm is None:
                self.api_vlm = OpenAIVLMRecognizer(self.args.vlm_model, 1, True)
            return self.api_vlm
        return None

    def _run_vlm(self, mode_id: int, packet: FramePacket, local: Recognition) -> Recognition:
        recognizer = self._vlm_for(mode_id)
        if recognizer is None:
            return Recognition("vlm_unavailable", 0.0, None, None, "idle", "vlm", "recognizer unavailable")
        return recognizer.recognize(packet, local)

    def _vlm_worker(self, mode_id: int) -> AsyncVLMWorker:
        provider = "local" if mode_id in {1, 3} else "api"
        if provider not in self.vlm_workers:
            source = "vlm_local" if provider == "local" else "vlm_api"
            self.vlm_workers[provider] = AsyncVLMWorker(self._run_vlm, source)
        return self.vlm_workers[provider]

    def _vlm_context(self, source_mode: int, recognizer_mode_id: int) -> tuple[int, int, int]:
        return self.vlm_generation, source_mode, recognizer_mode_id

    def _poll_vlm(self, source_mode: int, recognizer_mode_id: int, t_s: float) -> None:
        expected_context = self._vlm_context(source_mode, recognizer_mode_id)
        for worker in self.vlm_workers.values():
            result = worker.poll()
            if result is None:
                continue
            context, recognition = result
            if context != expected_context:
                continue
            self.last_vlm = recognition
            recognizer_mode = self._recognizer_mode(recognizer_mode_id)
            combined = combine_recognition(recognizer_mode, self.last_local, self.last_vlm)
            self.last_recognition = combined
            self._set_action(combined, self.current_action_mode, t_s)
            if recognition.label.endswith("_error"):
                error_key = recognition.label, recognition.summary
                if error_key not in self.reported_vlm_errors:
                    print(f"[vision] {recognition.label}: {recognition.summary}")
                    self.reported_vlm_errors.add(error_key)

    def _action_model(self, value: int) -> str:
        return {0: "reactive", 1: "social", 2: "reach", 3: "none"}.get(value, "reactive")

    def update(
        self,
        robot_id: int,
        links: dict[str, int],
        t_s: float,
        step: int,
        vision_enabled: bool = True,
        poll_controls: bool = True,
        scene_table: int = 1,
        scene_objects: int = 1,
    ) -> str:
        if poll_controls:
            source_mode = self.source_buttons.update()
            recognizer_mode_id = self.recognizer_buttons.update()
            action_mode_id = self.action_buttons.update()
            preview_mode = self.preview_buttons.update()
        else:
            source_mode = self.current_source_mode
            recognizer_mode_id = self.current_recognizer_mode
            action_mode_id = self.current_action_mode
            preview_mode = self.current_preview_mode

        source_changed = source_mode != self.current_source_mode
        recognizer_changed = recognizer_mode_id != self.current_recognizer_mode
        action_changed = action_mode_id != self.current_action_mode
        preview_changed = preview_mode != self.current_preview_mode
        scene_changed = (scene_table, scene_objects) != self.current_scene
        was_active = self.vision_active
        became_active = vision_enabled and not was_active
        became_inactive = not vision_enabled and was_active
        self.current_source_mode = source_mode
        self.current_recognizer_mode = recognizer_mode_id
        self.current_action_mode = action_mode_id
        self.current_preview_mode = preview_mode
        self.current_scene = (scene_table, scene_objects)
        self.vision_active = vision_enabled

        activation_changed = became_active or became_inactive
        perception_changed = source_changed or recognizer_changed or (scene_changed and source_mode == 2)
        if perception_changed or activation_changed:
            self.vlm_generation += 1
            self.vlm_frame_counter = 0
            self.last_vlm = Recognition("nothing", 0.0, None, None, "idle", "none", "waiting for VLM")
            self.last_local = Recognition("nothing", 0.0, None, None, "idle", "none", "waiting for frame")
            self.last_recognition = Recognition("nothing", 0.0, None, None, "idle", "none", "")
            self.organizer.reset()
        self._poll_vlm(source_mode, recognizer_mode_id, t_s)

        if not vision_enabled:
            self.last_packet = None
            self.clear_action()
            if self.capture_worker is not None and (became_inactive or source_changed):
                self.capture_worker.turn_off()
            return "off (random mode)"

        if source_mode == 0:
            self.last_packet = None
            self.clear_action()
            if self.capture_worker is not None and (source_changed or became_active):
                self.capture_worker.turn_off()
            return "off"

        worker = self._worker()
        if preview_mode == 0 and preview_changed:
            worker.hide()

        if source_changed:
            self.last_packet = None
            self.last_recognition = Recognition("nothing", 0.0, None, None, "idle", "none", "")
            self.clear_action()

        if scene_changed and source_mode == 2:
            self.last_packet = None
            self.clear_action()

        if action_changed and self._action_model(action_mode_id) == "none":
            self.clear_action()

        preview_due = preview_mode == 1 and (
            source_changed
            or preview_changed
            or (scene_changed and source_mode == 2)
            or became_active
            or step % max(1, self.args.preview_every) == 0
        )
        recognition_due = (
            source_changed
            or recognizer_changed
            or action_changed
            or (scene_changed and source_mode == 2)
            or became_active
            or step % max(1, self.args.vision_every) == 0
        )
        capture_due = preview_due or recognition_due

        if capture_due:
            source = "webcam" if source_mode == 1 else "synthetic"
            pose = None
            if source == "synthetic":
                eye, target, up = sensor_pose(robot_id, links, self.args.sensor_eye)
                pose = (eye.tolist(), target.tolist(), up.tolist())
            worker.request(
                source,
                preview_mode == 1,
                self.args.camera_index,
                pose,
                scene_table,
                scene_objects,
            )

        source = "webcam" if source_mode == 1 else "synthetic"
        expected_scene = (scene_table, scene_objects) if source == "synthetic" else None
        latest_packet = worker.latest(source, expected_scene)
        if latest_packet is not None:
            self.last_packet = latest_packet
        packet = self.last_packet
        if packet is None:
            return worker.last_error or "waiting for camera"

        if recognition_due or self.last_recognition.source == "none":
            info = self.organizer.organize(packet)
            local = self.opencv_recognizer.recognize(info)
            self.last_local = local
            recognizer_mode = self._recognizer_mode(recognizer_mode_id)
            if recognizer_mode in {"vlm", "hybrid"}:
                vlm_due = self.vlm_frame_counter % max(1, self.args.vlm_every) == 0
                if vlm_due:
                    packet_copy = FramePacket(
                        frame_bgr=packet.frame_bgr.copy(),
                        depth_m=None if packet.depth_m is None else packet.depth_m.copy(),
                        timestamp_s=packet.timestamp_s,
                        source=packet.source,
                    )
                    submitted = self._vlm_worker(recognizer_mode_id).submit(
                        self._vlm_context(source_mode, recognizer_mode_id),
                        recognizer_mode_id,
                        packet_copy,
                        local,
                    )
                    if submitted:
                        self.vlm_frame_counter += 1
                else:
                    self.vlm_frame_counter += 1

            rec = combine_recognition(recognizer_mode, local, self.last_vlm)
            self.last_recognition = rec
            self._set_action(rec, action_mode_id, t_s)
        return self.last_recognition.label


def manual_targets(joint_values_deg: dict[str, float]) -> dict[str, float]:
    return {name: math.radians(value) for name, value in joint_values_deg.items()}


class RandomBehavior:
    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.next_change_s = 0.0
        self.targets: dict[str, float] = {}

    def reset(self) -> None:
        self.next_change_s = 0.0
        self.targets = {}

    def targets_for(self, t_s: float, intensity: float) -> dict[str, float]:
        if t_s >= self.next_change_s or not self.targets:
            self.next_change_s = t_s + self.rng.uniform(1.2, 3.5)
            scale = clamp(intensity, 0.0, 1.0)
            self.targets = {
                "torso_pitch": math.radians(self.rng.uniform(-8.0, 10.0) * scale),
                "torso_roll": math.radians(self.rng.uniform(-5.0, 5.0) * scale),
                "torso_yaw": math.radians(self.rng.uniform(-12.0, 12.0) * scale),
                "neck_pitch": math.radians(self.rng.uniform(-12.0, 8.0) * scale),
                "neck_roll": math.radians(self.rng.uniform(-6.0, 6.0) * scale),
                "neck_yaw": math.radians(self.rng.uniform(-35.0, 35.0) * scale),
                "r_shoulder_pitch": math.radians(self.rng.uniform(-55.0, -18.0)),
                "r_shoulder_roll": math.radians(self.rng.uniform(18.0, 75.0)),
                "r_shoulder_yaw": math.radians(self.rng.uniform(-15.0, 30.0) * scale),
                "r_elbow": math.radians(self.rng.uniform(45.0, 95.0)),
                "l_shoulder_pitch": math.radians(self.rng.uniform(-55.0, -18.0)),
                "l_shoulder_roll": math.radians(self.rng.uniform(18.0, 75.0)),
                "l_shoulder_yaw": math.radians(self.rng.uniform(-30.0, 15.0) * scale),
                "l_elbow": math.radians(self.rng.uniform(45.0, 95.0)),
            }
        return dict(self.targets)


def behavior_targets(
    mode: int,
    t_s: float,
    speed: float,
    intensity: float,
    joint_values_deg: dict[str, float],
    random_behavior: RandomBehavior,
) -> dict[str, float]:
    targets = manual_targets(joint_values_deg)
    amp = clamp(intensity, 0.0, 1.0)
    phase = 2.0 * math.pi * speed * t_s

    if mode == 1:
        targets["torso_pitch"] = math.radians(4.0 * amp * math.sin(phase * 0.35))
        targets["neck_pitch"] = math.radians(3.0 * amp * math.sin(phase * 0.35 + 0.6))
    elif mode == 2:
        targets["neck_yaw"] = math.radians(35.0 * amp * math.sin(phase * 0.45))
        targets["neck_pitch"] = math.radians(-6.0 + 10.0 * amp * math.sin(phase * 0.28))
        targets["neck_roll"] = math.radians(5.0 * amp * math.sin(phase * 0.31))
    elif mode == 3:
        targets["r_shoulder_pitch"] = math.radians(-45.0 + 20.0 * amp * math.sin(phase))
        targets["r_shoulder_roll"] = math.radians(50.0 + 22.0 * amp * math.sin(phase * 0.7))
        targets["r_elbow"] = math.radians(70.0 + 25.0 * amp * math.sin(phase + 0.7))
        targets["l_shoulder_pitch"] = math.radians(-35.0 - 12.0 * amp * math.sin(phase))
        targets["l_elbow"] = math.radians(58.0 - 12.0 * amp * math.sin(phase + 0.7))
    elif mode == 4:
        targets["torso_pitch"] = math.radians(10.0 * amp * math.sin(phase * 0.35))
        targets["neck_pitch"] = math.radians(-8.0 * amp)
        targets["r_shoulder_pitch"] = math.radians(-35.0 + 8.0 * amp * math.sin(phase))
        targets["l_shoulder_pitch"] = math.radians(-35.0 - 8.0 * amp * math.sin(phase))
    elif mode == 5:
        targets.update(random_behavior.targets_for(t_s * speed, intensity))

    return targets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive control panel for pyCub in PyBullet.")
    parser.add_argument(
        "--urdf",
        choices=["simple", "full"],
        default="full",
        help="Robot URDF to load from the official icub_pybullet package.",
    )
    parser.add_argument(
        "--real-time",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use PyBullet's real-time physics server (default: enabled).",
    )
    parser.add_argument("--update-hz", type=float, default=DEFAULT_UPDATE_HZ, help="Simulation/control update rate.")
    parser.add_argument("--fixed-base", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--show-sensor-camera",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start with the synthetic eye source and RGB/depth preview selected (default: enabled).",
    )
    parser.add_argument("--sensor-eye", choices=["l_eye", "r_eye"], default="l_eye")
    parser.add_argument("--mouse-move-sensitivity", type=float, default=0.4)
    parser.add_argument("--mouse-wheel-sensitivity", type=float, default=0.03)
    parser.add_argument("--camera-every", type=int, default=4, help="Poll changed PyBullet view controls every N steps.")
    parser.add_argument("--control-every", type=int, default=12, help="Poll behavior and vision controls every N steps.")
    parser.add_argument("--random-seed", type=int, default=7)
    parser.add_argument("--initial-mode", type=int, choices=range(0, 6), default=0)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--vision-width", "--sensor-width", dest="vision_width", type=int, default=320)
    parser.add_argument("--vision-height", "--sensor-height", dest="vision_height", type=int, default=240)
    parser.add_argument("--vision-every", type=int, default=15)
    parser.add_argument("--preview-every", "--sensor-every", dest="preview_every", type=int, default=6)
    parser.add_argument("--show-vision-debug", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vlm-every", type=int, default=90)
    parser.add_argument("--local-vlm-model", default="moondream:latest")
    parser.add_argument("--vlm-model", default="gpt-5.5")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--ollama-auto-start", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-runtime-s", type=float, default=0.0, help="0 runs until the Sim window is closed.")
    parser.add_argument("--smoke-test-switches", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--smoke-remove-debug-controls", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dt_s = 1.0 / max(1.0, args.update_hz)
    root = Path(icub_pybullet.__file__).resolve().parent
    urdf_path = root / "iCub" / f"{args.urdf}.urdf"

    mouse_move = clamp(args.mouse_move_sensitivity, 0.05, 2.0)
    mouse_wheel = clamp(args.mouse_wheel_sensitivity, 0.001, 0.2)
    gui_options = f"--mouse_move_multiplier={mouse_move:.4f} --mouse_wheel_multiplier={mouse_wheel:.4f}"
    if p.connect(p.GUI, options=gui_options) < 0:
        raise RuntimeError("Could not open the PyBullet GUI.")
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
    p.setGravity(0.0, 0.0, -9.81)
    p.setTimeStep(dt_s)

    load_ground_plane()
    scene_bodies = add_vision_scene()
    scene_table_mode = 1
    scene_object_mode = 1
    set_vision_scene(scene_bodies, scene_table_mode, scene_object_mode)
    robot_id = p.loadURDF(
        str(urdf_path),
        basePosition=ROBOT_BASE_POSITION,
        baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
        useFixedBase=args.fixed_base,
    )
    joints = joint_name_map(robot_id)
    limits = {name: joint_limits(robot_id, joint_id) for name, joint_id in joints.items()}
    links = link_name_map(robot_id)
    reset_pose(robot_id, joints)
    hold_current_pose(robot_id, joints, limits)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)

    camera_sliders = add_camera_controls()
    behavior_sliders = add_behavior_controls()
    reset_trigger = DebugTrigger("reset pose")
    joint_sliders = add_joint_controls(robot_id, joints)
    behavior_buttons = DebugButtonGroup("behavior", BEHAVIOR_LABELS, args.initial_mode)
    scene_table_buttons = DebugButtonGroup("scene table", SCENE_TABLE_LABELS, scene_table_mode)
    scene_object_buttons = DebugButtonGroup("scene object", SCENE_OBJECT_LABELS, scene_object_mode)
    vision_controller = SimVisionController(args)
    camera_values = dict(CAMERA_DEFAULTS)
    camera_slider_values = dict(CAMERA_DEFAULTS)
    pointer_camera = PointerCameraController()
    behavior_values = {"speed": 1.0, "intensity": 0.4, "base_tilt": 0.0}
    joint_values = dict(MANUAL_JOINTS_DEG)
    mode = args.initial_mode
    apply_camera(robot_id, joints, camera_values)
    p.setRealTimeSimulation(1 if args.real_time else 0)

    print("Interactive pyCub control panel")
    print(f"URDF: {urdf_path}")
    print("Behavior modes:", ", ".join(f"{k}={v}" for k, v in BEHAVIOR_LABELS.items()))
    print("Use the PyBullet debug sliders on the left side of the GUI.")
    print("Camera: Option/Control + drag to orbit, Shift + drag to pan, two-finger scroll to zoom.")

    previous_base_tilt = 0.0
    random_behavior = RandomBehavior(args.random_seed)
    last_applied_targets: dict[str, float] = {}
    last_behavior_update_s = 0.0
    step = 0
    simulation_started_s = time.perf_counter()
    control_elapsed_s = 0.0
    last_smoke_phase = -1
    debug_controls_removed = False
    try:
        while p.isConnected():
            t_s = time.perf_counter() - simulation_started_s
            if args.smoke_remove_debug_controls and not debug_controls_removed and t_s >= 1.0:
                p.removeAllUserDebugItems()
                debug_controls_removed = True
                print("[smoke] removed all Debug Parameters")
            control_due = step % max(1, args.control_every) == 0
            mode_changed = False
            reset_requested = False
            if control_due:
                if args.smoke_test_switches:
                    smoke_phase = min(int(t_s / 1.5), len(SMOKE_SWITCH_STATES) - 1)
                    if smoke_phase != last_smoke_phase:
                        behavior, source, recognizer, action, preview, table, objects = SMOKE_SWITCH_STATES[smoke_phase]
                        behavior_buttons.selected = behavior
                        vision_controller.source_buttons.selected = source
                        vision_controller.recognizer_buttons.selected = recognizer
                        vision_controller.action_buttons.selected = action
                        vision_controller.preview_buttons.selected = preview
                        scene_table_buttons.selected = table
                        scene_object_buttons.selected = objects
                        last_smoke_phase = smoke_phase
                        print(
                            f"[smoke {smoke_phase + 1}/{len(SMOKE_SWITCH_STATES)}] "
                            f"behavior={behavior} source={source} recognizer={recognizer} "
                            f"action={action} preview={preview} table={table} objects={objects}"
                        )
                new_mode = behavior_buttons.update()
                mode_changed = new_mode != mode
                mode = new_mode
                if mode_changed and mode == 5:
                    random_behavior.reset()
                behavior_values = read_values(behavior_sliders, behavior_values)
                if mode == 0:
                    joint_values = read_values(joint_sliders, joint_values)
                reset_requested = reset_trigger.fired()
                if reset_requested and mode == 0:
                    for slider_id in joint_sliders.values():
                        remove_debug_item(slider_id)
                    joint_sliders = add_joint_controls(robot_id, joints)
                    joint_values = dict(MANUAL_JOINTS_DEG)
                new_scene_table_mode = scene_table_buttons.update()
                new_scene_object_mode = scene_object_buttons.update()
                if (new_scene_table_mode, new_scene_object_mode) != (scene_table_mode, scene_object_mode):
                    scene_table_mode = new_scene_table_mode
                    scene_object_mode = new_scene_object_mode
                    set_vision_scene(scene_bodies, scene_table_mode, scene_object_mode)

            if reset_requested:
                reset_pose(robot_id, joints)
                hold_current_pose(robot_id, joints, limits)

            base_tilt = behavior_values["base_tilt"]
            if abs(base_tilt - previous_base_tilt) > 1e-4:
                pitch_rad = math.radians(base_tilt)
                p.resetBasePositionAndOrientation(
                    robot_id,
                    ROBOT_BASE_POSITION,
                    p.getQuaternionFromEuler([0.0, pitch_rad, 0.0]),
                )
                previous_base_tilt = base_tilt

            if step % max(1, args.camera_every) == 0:
                camera_values = pointer_camera.update(camera_values)
                new_slider_values = read_values(camera_sliders, camera_slider_values)
                changed_camera_fields = {
                    name
                    for name, value in new_slider_values.items()
                    if abs(value - camera_slider_values.get(name, value)) > 1e-4
                }
                for name in changed_camera_fields - {"follow_head"}:
                    camera_values[name] = new_slider_values[name]
                camera_values["follow_head"] = new_slider_values["follow_head"]
                if changed_camera_fields or camera_values["follow_head"] >= 0.5:
                    apply_camera(robot_id, joints, camera_values)
                camera_slider_values = new_slider_values

            vision_controller.update(
                robot_id,
                links,
                t_s,
                step,
                vision_enabled=mode != 5,
                poll_controls=control_due,
                scene_table=scene_table_mode,
                scene_objects=scene_object_mode,
            )
            if reset_requested:
                vision_controller.clear_action()

            behavior_joint_targets = behavior_targets(
                mode,
                t_s,
                behavior_values["speed"],
                behavior_values["intensity"],
                joint_values,
                random_behavior,
            )
            targets = compose_joint_targets(behavior_joint_targets, vision_controller.action_targets())
            max_velocity = 0.45 + 1.8 * behavior_values["speed"]
            targets_changed = set(targets) != set(last_applied_targets) or values_changed(
                last_applied_targets,
                targets,
                tolerance=math.radians(0.1),
            )
            animated_due = mode in {1, 2, 3, 4} and t_s - last_behavior_update_s >= 1.0 / 30.0
            if mode_changed or reset_requested or animated_due or (mode in {0, 5} and targets_changed):
                apply_joint_targets(robot_id, joints, limits, targets, max_velocity)
                last_applied_targets = dict(targets)
                last_behavior_update_s = t_s
            if not args.real_time:
                p.stepSimulation()
            step += 1
            if args.max_runtime_s > 0.0 and t_s >= args.max_runtime_s:
                break
    finally:
        control_elapsed_s = time.perf_counter() - simulation_started_s
        vision_controller.close()
        if p.isConnected():
            p.disconnect()
    if step > 0 and control_elapsed_s > 0.0:
        print(f"Average Sim control rate: {step / control_elapsed_s:.1f} Hz")


if __name__ == "__main__":
    main()
