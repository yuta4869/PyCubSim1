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
import random
import sys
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


CAMERA_DEFAULTS = {
    "distance": 2.0,
    "yaw": 45.0,
    "pitch": -20.0,
    "target_x": 0.0,
    "target_y": 0.0,
    "target_z": 0.85,
    "follow_head": 0.0,
}


MANUAL_JOINTS_DEG = {
    "torso_pitch": 0.0,
    "torso_roll": 0.0,
    "torso_yaw": 0.0,
    "neck_pitch": 0.0,
    "neck_roll": 0.0,
    "neck_yaw": 0.0,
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
    for name, deg in MANUAL_JOINTS_DEG.items():
        joint_id = joints.get(name)
        if joint_id is not None:
            p.resetJointState(robot_id, joint_id, math.radians(deg))


def add_vision_scene(physics_client_id: int = 0) -> list[int]:
    bodies: list[int] = []

    def add_box(position: list[float], half_extents: list[float], color: list[float]) -> None:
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
        bodies.append(
            p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=collision,
                baseVisualShapeIndex=visual,
                basePosition=position,
                physicsClientId=physics_client_id,
            )
        )

    add_box([-1.3, 0.0, 0.72], [0.48, 0.58, 0.04], [0.45, 0.48, 0.52, 1.0])
    add_box([-1.08, -0.28, 0.90], [0.12, 0.12, 0.14], [0.9, 0.08, 0.06, 1.0])
    add_box([-1.36, 0.0, 0.88], [0.11, 0.11, 0.12], [0.08, 0.75, 0.16, 1.0])
    add_box([-1.62, 0.28, 0.91], [0.12, 0.12, 0.15], [0.05, 0.18, 0.9, 1.0])
    return bodies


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
        self.last_values = {value: p.readUserDebugParameter(button_id) for value, button_id in self.button_ids.items()}

    def update(self) -> int:
        for value, button_id in self.button_ids.items():
            current = p.readUserDebugParameter(button_id)
            if current != self.last_values[value]:
                self.selected = value
                self.last_values[value] = current
        return self.selected


def add_behavior_controls() -> dict[str, int]:
    return {
        "speed": p.addUserDebugParameter("behavior speed", 0.1, 2.5, 1.0),
        "intensity": p.addUserDebugParameter("behavior intensity", 0.0, 1.0, 0.4),
        "base_tilt": p.addUserDebugParameter("whole body tilt deg", -60.0, 60.0, 0.0),
        "reset": p.addUserDebugParameter("reset pose trigger", 0.0, 1.0, 0.0),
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


def read_values(sliders: dict[str, int]) -> dict[str, float]:
    return {name: float(p.readUserDebugParameter(slider_id)) for name, slider_id in sliders.items()}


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


def pump_cv_events() -> None:
    import cv2

    if hasattr(cv2, "pollKey"):
        cv2.pollKey()
    else:
        cv2.waitKey(1)


def camera_worker_main(shared_state, width: int, height: int) -> None:
    import cv2

    (
        stop_flag,
        command_sequence,
        command_source,
        command_preview,
        command_camera_index,
        command_pose,
        result_sequence,
        result_source,
        result_length,
        result_error_length,
        result_buffer,
        result_error_buffer,
    ) = shared_state
    client_id = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client_id)
    p.loadURDF("plane.urdf", physicsClientId=client_id)
    add_vision_scene(client_id)
    webcam = None
    webcam_index = -1
    webcam_retry_after_s = 0.0
    rgb_open = False
    depth_open = False
    last_command_sequence = -1

    result_bytes = np.frombuffer(result_buffer, dtype=np.uint8)
    error_bytes = np.frombuffer(result_error_buffer, dtype=np.uint8)

    def publish_error(source: int, message: str) -> None:
        encoded = message.encode("utf-8", errors="replace")[: len(error_bytes)]
        error_bytes[:] = 0
        if encoded:
            error_bytes[: len(encoded)] = np.frombuffer(encoded, dtype=np.uint8)
        result_source.value = source
        result_length.value = 0
        result_error_length.value = len(encoded)
        result_sequence.value += 1

    def publish_frame(source: int, frame_bgr: np.ndarray) -> None:
        ok, encoded = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            publish_error(source, "Could not encode camera frame.")
            return
        flattened = encoded.reshape(-1)
        if flattened.size > result_bytes.size:
            publish_error(source, "Encoded camera frame exceeded the shared buffer.")
            return
        result_bytes[: flattened.size] = flattened
        result_source.value = source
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
            if sequence == last_command_sequence:
                time.sleep(0.005)
                continue
            last_command_sequence = sequence
            source_code = command_source.value
            show_preview = bool(command_preview.value)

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

            camera_index = command_camera_index.value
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
                pose = list(command_pose)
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
            publish_frame(source_code, frame_bgr)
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
        self.result_sequence = context.Value("q", 0, lock=False)
        self.result_source = context.Value("i", 0, lock=False)
        self.result_length = context.Value("i", 0, lock=False)
        self.result_error_length = context.Value("i", 0, lock=False)
        self.result_buffer = context.Array("B", width * height * 3, lock=False)
        self.result_error_buffer = context.Array("B", 256, lock=False)
        self.shared_state = (
            self.stop_flag,
            self.command_sequence,
            self.command_source,
            self.command_preview,
            self.command_camera_index,
            self.command_pose,
            self.result_sequence,
            self.result_source,
            self.result_length,
            self.result_error_length,
            self.result_buffer,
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
        width: int,
        height: int,
        camera_index: int,
        pose=None,
    ) -> None:
        del width, height
        self.command_source.value = self.SOURCE_CODES[source]
        self.command_preview.value = int(show_preview)
        self.command_camera_index.value = camera_index
        if pose is not None:
            flattened_pose = [coordinate for vector in pose for coordinate in vector]
            self.command_pose[:] = flattened_pose
        self.command_sequence.value += 1

    def hide(self) -> None:
        self.command_preview.value = 0
        self.command_sequence.value += 1

    def turn_off(self) -> None:
        self.command_source.value = 0
        self.command_preview.value = 0
        self.command_sequence.value += 1

    def latest(self, expected_source: str) -> FramePacket | None:
        import cv2

        sequence = self.result_sequence.value
        if sequence == self.last_result_sequence:
            return None
        self.last_result_sequence = sequence
        expected_code = self.SOURCE_CODES[expected_source]
        if self.result_source.value != expected_code:
            return None
        error_length = self.result_error_length.value
        if error_length > 0:
            error_view = np.frombuffer(self.result_error_buffer, dtype=np.uint8, count=error_length)
            self.last_error = error_view.tobytes().decode("utf-8", errors="replace")
            return None
        length = self.result_length.value
        if length <= 0:
            return None
        encoded = np.frombuffer(self.result_buffer, dtype=np.uint8, count=length).copy()
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            return None
        self.last_error = ""
        return FramePacket(frame_bgr=frame, timestamp_s=time.time(), source=expected_source)

    def close(self) -> None:
        self.stop_flag.value = 1
        self.process.join(timeout=2.0)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1.0)


def draw_sensor_camera(
    robot_id: int,
    links: dict[str, int],
    preferred_eye: str,
    width: int,
    height: int,
    near: float = 0.02,
    far: float = 5.0,
) -> None:
    import cv2

    eye, target, up = sensor_pose(robot_id, links, preferred_eye)
    view = p.computeViewMatrix(eye, target, up)
    projection = p.computeProjectionMatrixFOV(
        fov=70.0,
        aspect=float(width) / float(height),
        nearVal=near,
        farVal=far,
    )
    _, _, rgba, depth, _ = p.getCameraImage(
        width,
        height,
        viewMatrix=view,
        projectionMatrix=projection,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,
    )

    rgb = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
    depth_buffer = np.asarray(depth, dtype=np.float32).reshape(height, width)
    metric_depth = far * near / (far - (far - near) * depth_buffer)
    depth_display = depth_colormap(metric_depth, near, far)

    cv2.imshow("iCub sensor RGB", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imshow("iCub sensor depth", depth_display)
    pump_cv_events()


def capture_sensor_frame(
    robot_id: int,
    links: dict[str, int],
    preferred_eye: str,
    width: int,
    height: int,
    near: float = 0.02,
    far: float = 5.0,
    render_client_id: int | None = None,
) -> FramePacket:
    import cv2

    eye, target, up = sensor_pose(robot_id, links, preferred_eye)
    view = p.computeViewMatrix(eye, target, up)
    projection = p.computeProjectionMatrixFOV(
        fov=70.0,
        aspect=float(width) / float(height),
        nearVal=near,
        farVal=far,
    )
    renderer = p.ER_TINY_RENDERER if render_client_id is not None else p.ER_BULLET_HARDWARE_OPENGL
    _, _, rgba, depth, _ = p.getCameraImage(
        width,
        height,
        viewMatrix=view,
        projectionMatrix=projection,
        renderer=renderer,
        physicsClientId=0 if render_client_id is None else render_client_id,
    )
    rgb = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    depth_buffer = np.asarray(depth, dtype=np.float32).reshape(height, width)
    depth_m = far * near / (far - (far - near) * depth_buffer)
    return FramePacket(frame_bgr=bgr, depth_m=depth_m, timestamp_s=time.time(), source=f"synthetic:{preferred_eye}")


def apply_action_command(
    robot_id: int,
    joints: dict[str, int],
    limits: dict[str, tuple[float, float]],
    command,
    enabled: bool,
) -> None:
    if not enabled:
        return
    mapping = {
        "neck_yaw": command.neck_yaw,
        "neck_pitch": command.neck_pitch,
        "neck_roll": command.neck_roll,
        "torso_pitch": command.torso_pitch,
        "r_shoulder_pitch": command.r_shoulder_pitch,
        "r_shoulder_roll": command.r_shoulder_roll,
        "r_elbow": command.r_elbow,
        "l_shoulder_pitch": command.l_shoulder_pitch,
        "l_shoulder_roll": command.l_shoulder_roll,
        "l_elbow": command.l_elbow,
    }
    apply_joint_targets(robot_id, joints, limits, mapping, command.speed)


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
        self.action_buttons = DebugButtonGroup("vision action", self.ACTION_LABELS, 1)
        self.preview_buttons = DebugButtonGroup("vision preview", self.PREVIEW_LABELS, int(args.show_vision_debug))
        self.capture_worker = None
        self.organizer = OpenCVOrganizer()
        self.opencv_recognizer = OpenCVRecognizer()
        self.local_vlm = None
        self.api_vlm = None
        self.last_recognition = Recognition("nothing", 0.0, None, None, "idle", "none", "")
        self.last_packet = None
        self.current_source_mode = 0
        self.current_recognizer_mode = 0
        self.current_action_mode = 1
        self.current_preview_mode = int(args.show_vision_debug)
        self.vision_active = True
        self.pending_action = None
        self.last_action_key = None
        self.action_generators = {
            value: ActionGenerator(self._action_model(value), seed=args.random_seed)
            for value in self.ACTION_LABELS
        }

    def close(self) -> None:
        if self.capture_worker is not None:
            self.capture_worker.close()
            self.capture_worker = None

    def _worker(self) -> VisionCaptureWorker:
        if self.capture_worker is None:
            self.capture_worker = VisionCaptureWorker(self.args.vision_width, self.args.vision_height)
        return self.capture_worker

    def apply_pending_action(
        self,
        robot_id: int,
        joints: dict[str, int],
        limits: dict[str, tuple[float, float]],
    ) -> None:
        if self.pending_action is None:
            return
        command, enabled = self.pending_action
        self.pending_action = None
        apply_action_command(robot_id, joints, limits, command, enabled)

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
                    self.args.vlm_every,
                    True,
                    self.args.ollama_url,
                )
            return self.local_vlm
        if value in {2, 4}:
            if self.api_vlm is None:
                self.api_vlm = OpenAIVLMRecognizer(self.args.vlm_model, self.args.vlm_every, True)
            return self.api_vlm
        return None

    def _action_model(self, value: int) -> str:
        return {0: "reactive", 1: "social", 2: "reach", 3: "none"}.get(value, "reactive")

    def update(
        self,
        robot_id: int,
        joints: dict[str, int],
        limits: dict[str, tuple[float, float]],
        links: dict[str, int],
        t_s: float,
        step: int,
        vision_enabled: bool = True,
        poll_controls: bool = True,
    ) -> str:
        if poll_controls:
            source_mode = self.source_buttons.update()
            recognizer_mode_id = self.recognizer_buttons.update()
            action_mode_id = self.action_buttons.update()
            preview_mode = self.preview_buttons.update()
            self.current_recognizer_mode = recognizer_mode_id
            self.current_action_mode = action_mode_id
        else:
            source_mode = self.current_source_mode
            recognizer_mode_id = self.current_recognizer_mode
            action_mode_id = self.current_action_mode
            preview_mode = self.current_preview_mode

        source_changed = source_mode != self.current_source_mode
        preview_changed = preview_mode != self.current_preview_mode
        was_active = self.vision_active
        became_active = vision_enabled and not was_active
        became_inactive = not vision_enabled and was_active
        self.current_source_mode = source_mode
        self.current_preview_mode = preview_mode
        self.vision_active = vision_enabled

        if not vision_enabled:
            self.last_packet = None
            if self.capture_worker is not None and (became_inactive or source_changed):
                self.capture_worker.turn_off()
            return "off (random mode)"

        if source_mode == 0:
            self.last_packet = None
            if self.capture_worker is not None and (source_changed or became_active):
                self.capture_worker.turn_off()
            return "off"

        worker = self._worker()
        if preview_mode == 0 and preview_changed:
            worker.hide()

        if source_changed:
            self.last_packet = None
            self.last_recognition = Recognition("nothing", 0.0, None, None, "idle", "none", "")
            self.last_action_key = None

        preview_due = preview_mode == 1 and (
            source_changed or preview_changed or became_active or step % max(1, self.args.preview_every) == 0
        )
        recognition_due = source_changed or became_active or step % max(1, self.args.vision_every) == 0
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
                self.args.vision_width,
                self.args.vision_height,
                self.args.camera_index,
                pose,
            )

        source = "webcam" if source_mode == 1 else "synthetic"
        latest_packet = worker.latest(source)
        if latest_packet is not None:
            self.last_packet = latest_packet
        packet = self.last_packet
        if packet is None:
            return worker.last_error or "waiting for camera"

        if recognition_due or self.last_recognition.source == "none":
            info = self.organizer.organize(packet)
            local = self.opencv_recognizer.recognize(info)
            vlm = Recognition()
            recognizer_mode = self._recognizer_mode(recognizer_mode_id)
            if recognizer_mode in {"vlm", "hybrid"}:
                try:
                    vlm_recognizer = self._vlm_for(recognizer_mode_id)
                    if vlm_recognizer is not None:
                        vlm = vlm_recognizer.recognize(packet, local)
                except Exception as exc:
                    vlm = Recognition("vlm_error", 0.0, None, None, "idle", "vlm", str(exc))

            rec = combine_recognition(recognizer_mode, local, vlm)
            self.last_recognition = rec
            action_model = self._action_model(action_mode_id)
            action_key = (
                action_mode_id,
                rec.label,
                rec.action_hint,
                None if rec.target_x is None else round(rec.target_x / 0.05),
                None if rec.target_y is None else round(rec.target_y / 0.05),
                round(rec.confidence / 0.1),
            )
            if action_key != self.last_action_key:
                command = self.action_generators[action_mode_id].command(rec, t_s)
                self.pending_action = (command, action_model != "none")
                self.last_action_key = action_key
        return self.last_recognition.label


def manual_targets(joint_values_deg: dict[str, float]) -> dict[str, float]:
    return {name: math.radians(value) for name, value in joint_values_deg.items()}


class RandomBehavior:
    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.next_change_s = 0.0
        self.targets: dict[str, float] = {}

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
        default="simple",
        help="Robot URDF to load from the official icub_pybullet package.",
    )
    parser.add_argument("--real-time", action="store_true", help="Use PyBullet's real-time physics server.")
    parser.add_argument("--update-hz", type=float, default=DEFAULT_UPDATE_HZ, help="Simulation/control update rate.")
    parser.add_argument("--fixed-base", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--show-sensor-camera",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start with the synthetic eye source and RGB/depth preview selected (default: enabled).",
    )
    parser.add_argument("--sensor-eye", choices=["l_eye", "r_eye"], default="l_eye")
    parser.add_argument("--sensor-width", type=int, default=240)
    parser.add_argument("--sensor-height", type=int, default=180)
    parser.add_argument("--sensor-every", type=int, default=12, help="Render sensor view every N simulation steps.")
    parser.add_argument("--camera-every", type=int, default=4, help="Poll changed PyBullet view controls every N steps.")
    parser.add_argument("--control-every", type=int, default=12, help="Poll behavior and vision controls every N steps.")
    parser.add_argument("--random-seed", type=int, default=7)
    parser.add_argument("--initial-mode", type=int, choices=range(0, 6), default=0)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--vision-width", type=int, default=320)
    parser.add_argument("--vision-height", type=int, default=240)
    parser.add_argument("--vision-every", type=int, default=15)
    parser.add_argument("--preview-every", type=int, default=6)
    parser.add_argument("--show-vision-debug", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vlm-every", type=int, default=90)
    parser.add_argument("--local-vlm-model", default="moondream:latest")
    parser.add_argument("--vlm-model", default="gpt-5.5")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--ollama-auto-start", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-runtime-s", type=float, default=0.0, help="0 runs until the Sim window is closed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dt_s = 1.0 / max(1.0, args.update_hz)
    root = Path(icub_pybullet.__file__).resolve().parent
    urdf_path = root / "iCub" / f"{args.urdf}.urdf"

    p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
    p.setGravity(0.0, 0.0, -9.81)
    p.setTimeStep(dt_s)

    p.loadURDF("plane.urdf")
    add_vision_scene()
    robot_id = p.loadURDF(
        str(urdf_path),
        basePosition=[0.0, 0.0, 0.8],
        baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
        useFixedBase=args.fixed_base,
    )
    joints = joint_name_map(robot_id)
    limits = {name: joint_limits(robot_id, joint_id) for name, joint_id in joints.items()}
    links = link_name_map(robot_id)
    reset_pose(robot_id, joints)

    camera_sliders = add_camera_controls()
    behavior_sliders = add_behavior_controls()
    joint_sliders = add_joint_controls(robot_id, joints)
    behavior_buttons = DebugButtonGroup("behavior", BEHAVIOR_LABELS, args.initial_mode)
    vision_controller = SimVisionController(args)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    camera_values = dict(CAMERA_DEFAULTS)
    behavior_values = {"speed": 1.0, "intensity": 0.4, "base_tilt": 0.0, "reset": 0.0}
    joint_values = dict(MANUAL_JOINTS_DEG)
    mode = args.initial_mode
    apply_camera(robot_id, joints, camera_values)
    p.setRealTimeSimulation(1 if args.real_time else 0)

    print("Interactive pyCub control panel")
    print(f"URDF: {urdf_path}")
    print("Behavior modes:", ", ".join(f"{k}={v}" for k, v in BEHAVIOR_LABELS.items()))
    print("Use the PyBullet debug sliders on the left side of the GUI.")

    previous_reset = 0.0
    previous_base_tilt = 0.0
    random_behavior = RandomBehavior(args.random_seed)
    last_behavior_targets = manual_targets(joint_values)
    last_behavior_update_s = 0.0
    step = 0
    simulation_started_s = time.perf_counter()
    control_elapsed_s = 0.0
    try:
        while p.isConnected():
            t_s = time.perf_counter() - simulation_started_s
            vision_controller.apply_pending_action(robot_id, joints, limits)
            control_due = step % max(1, args.control_every) == 0
            if control_due:
                mode = behavior_buttons.update()
                behavior_values = read_values(behavior_sliders)
                if mode == 0:
                    joint_values = read_values(joint_sliders)

            reset_value = behavior_values["reset"]
            if reset_value >= 0.5 and previous_reset < 0.5:
                reset_pose(robot_id, joints)
            previous_reset = reset_value

            base_tilt = behavior_values["base_tilt"]
            if abs(base_tilt - previous_base_tilt) > 1e-4:
                pitch_rad = math.radians(base_tilt)
                p.resetBasePositionAndOrientation(
                    robot_id,
                    [0.0, 0.0, 0.8],
                    p.getQuaternionFromEuler([0.0, pitch_rad, 0.0]),
                )
                previous_base_tilt = base_tilt

            targets = behavior_targets(
                mode,
                t_s,
                behavior_values["speed"],
                behavior_values["intensity"],
                joint_values,
                random_behavior,
            )
            max_velocity = 0.45 + 1.8 * behavior_values["speed"]
            behavior_changed = values_changed(last_behavior_targets, targets, tolerance=math.radians(0.1))
            animated_due = mode != 0 and t_s - last_behavior_update_s >= 1.0 / 30.0
            if (mode == 0 and behavior_changed) or animated_due:
                apply_joint_targets(robot_id, joints, limits, targets, max_velocity)
                last_behavior_targets = dict(targets)
                last_behavior_update_s = t_s

            if step % max(1, args.camera_every) == 0:
                new_camera_values = read_values(camera_sliders)
                if values_changed(camera_values, new_camera_values) or new_camera_values["follow_head"] >= 0.5:
                    apply_camera(robot_id, joints, new_camera_values)
                camera_values = new_camera_values

            vision_controller.update(
                robot_id,
                joints,
                limits,
                links,
                t_s,
                step,
                vision_enabled=mode != 5,
                poll_controls=control_due,
            )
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
