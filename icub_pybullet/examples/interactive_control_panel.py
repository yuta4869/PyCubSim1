"""
Interactive PyBullet control panel for the official pyCub iCub model.

This script uses the icub_pybullet package assets, but keeps the controls in
PyBullet debug sliders so camera framing and robot behavior can be adjusted
while the simulation is running.
"""

from __future__ import annotations

import argparse
import math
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
    annotate_debug,
    combine_recognition,
    ensure_ollama_running,
)


DEFAULT_UPDATE_HZ = 60.0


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


def set_joint(
    robot_id: int,
    joints: dict[str, int],
    name: str,
    target_rad: float,
    velocity: float,
    force: float = 35.0,
) -> None:
    joint_id = joints.get(name)
    if joint_id is None:
        return
    lower, upper = joint_limits(robot_id, joint_id)
    p.setJointMotorControl2(
        robot_id,
        joint_id,
        p.POSITION_CONTROL,
        targetPosition=clamp(target_rad, lower, upper),
        force=force,
        maxVelocity=velocity,
    )


def reset_pose(robot_id: int, joints: dict[str, int]) -> None:
    for name, deg in MANUAL_JOINTS_DEG.items():
        joint_id = joints.get(name)
        if joint_id is not None:
            p.resetJointState(robot_id, joint_id, math.radians(deg))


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
    local_up = np.array([0.0, 1.0, 0.0])
    local_offset = np.array([0.0, 0.0, 0.0])

    if link_id is None:
        link_id = links.get("head")
        local_offset = np.array([0.0, 0.0, 0.08])

    if link_id is None:
        base_pos, base_orn = p.getBasePositionAndOrientation(robot_id)
        center = np.array(base_pos, dtype=float) + np.array([0.0, 0.0, 1.2])
        rot = rotation_matrix(base_orn)
    else:
        link_state = p.getLinkState(robot_id, link_id, computeForwardKinematics=True)
        center = np.array(link_state[0], dtype=float)
        rot = rotation_matrix(link_state[1])

    eye = center + rot @ local_offset
    forward = rot @ local_forward
    up = rot @ local_up
    return eye, eye + forward, up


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
    depth_display = np.clip(metric_depth / 2.0, 0.0, 1.0)
    depth_display = (255 - (255 * depth_display)).astype(np.uint8)
    depth_display = cv2.applyColorMap(depth_display, cv2.COLORMAP_TURBO)

    cv2.imshow("iCub sensor RGB", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imshow("iCub sensor depth", depth_display)
    cv2.waitKey(1)


def capture_sensor_frame(
    robot_id: int,
    links: dict[str, int],
    preferred_eye: str,
    width: int,
    height: int,
    near: float = 0.02,
    far: float = 5.0,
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
    _, _, rgba, depth, _ = p.getCameraImage(
        width,
        height,
        viewMatrix=view,
        projectionMatrix=projection,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,
    )
    rgb = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    depth_buffer = np.asarray(depth, dtype=np.float32).reshape(height, width)
    depth_m = far * near / (far - (far - near) * depth_buffer)
    return FramePacket(frame_bgr=bgr, depth_m=depth_m, timestamp_s=time.time(), source=f"synthetic:{preferred_eye}")


def apply_action_command(robot_id: int, joints: dict[str, int], command, enabled: bool) -> None:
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
    for name, target in mapping.items():
        set_joint(robot_id, joints, name, target, command.speed)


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

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.source_buttons = DebugButtonGroup("vision source", self.SOURCE_LABELS, 0)
        self.recognizer_buttons = DebugButtonGroup("vision recognizer", self.RECOGNIZER_LABELS, 0)
        self.action_buttons = DebugButtonGroup("vision action", self.ACTION_LABELS, 1)
        self.webcam = None
        self.organizer = OpenCVOrganizer()
        self.opencv_recognizer = OpenCVRecognizer()
        self.local_vlm = None
        self.api_vlm = None
        self.last_recognition = Recognition("nothing", 0.0, None, None, "idle", "none", "")

    def close(self) -> None:
        if self.webcam is not None:
            self.webcam.release()
            self.webcam = None
        try:
            import cv2

            cv2.destroyWindow("pyCub sim vision")
        except Exception:
            pass

    def _read_webcam(self) -> FramePacket | None:
        import cv2

        if self.webcam is None:
            self.webcam = cv2.VideoCapture(self.args.camera_index)
            self.webcam.set(cv2.CAP_PROP_FRAME_WIDTH, self.args.vision_width)
            self.webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, self.args.vision_height)
            if not self.webcam.isOpened():
                print(f"Could not open webcam index {self.args.camera_index}.")
                self.webcam.release()
                self.webcam = None
                return None
        ok, frame = self.webcam.read()
        if not ok:
            return None
        return FramePacket(frame_bgr=frame, timestamp_s=time.time(), source=f"webcam:{self.args.camera_index}")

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

    def update(self, robot_id: int, joints: dict[str, int], links: dict[str, int], t_s: float, step: int) -> str:
        source_mode = self.source_buttons.update()
        recognizer_mode_id = self.recognizer_buttons.update()
        action_mode_id = self.action_buttons.update()

        if source_mode == 0 or step % max(1, self.args.vision_every) != 0:
            return self.last_recognition.label

        if source_mode != 1 and self.webcam is not None:
            self.webcam.release()
            self.webcam = None

        if source_mode == 1:
            packet = self._read_webcam()
        else:
            packet = capture_sensor_frame(
                robot_id,
                links,
                self.args.sensor_eye,
                self.args.vision_width,
                self.args.vision_height,
            )
        if packet is None:
            return "no frame"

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
        command = ActionGenerator(action_model, seed=self.args.random_seed).command(rec, t_s)
        apply_action_command(robot_id, joints, command, action_model != "none")

        if self.args.show_vision_debug:
            import cv2

            debug = annotate_debug(packet.frame_bgr, info, rec, action_model != "none")
            cv2.imshow("pyCub sim vision", debug)
            cv2.waitKey(1)
        return rec.label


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
    parser.add_argument("--real-time", action="store_true", help="Sleep between simulation steps.")
    parser.add_argument("--update-hz", type=float, default=DEFAULT_UPDATE_HZ, help="Simulation/control update rate.")
    parser.add_argument("--fixed-base", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--show-sensor-camera",
        action="store_true",
        help="Show updating OpenCV RGB/depth windows from the robot head or eye link.",
    )
    parser.add_argument("--sensor-eye", choices=["l_eye", "r_eye"], default="l_eye")
    parser.add_argument("--sensor-width", type=int, default=240)
    parser.add_argument("--sensor-height", type=int, default=180)
    parser.add_argument("--sensor-every", type=int, default=12, help="Render sensor view every N simulation steps.")
    parser.add_argument("--camera-every", type=int, default=4, help="Update the PyBullet view camera every N steps.")
    parser.add_argument("--random-seed", type=int, default=7)
    parser.add_argument("--initial-mode", type=int, choices=range(0, 6), default=0)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--vision-width", type=int, default=320)
    parser.add_argument("--vision-height", type=int, default=240)
    parser.add_argument("--vision-every", type=int, default=15)
    parser.add_argument("--show-vision-debug", action="store_true")
    parser.add_argument("--vlm-every", type=int, default=90)
    parser.add_argument("--local-vlm-model", default="moondream:latest")
    parser.add_argument("--vlm-model", default="gpt-5.5")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--ollama-auto-start", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dt_s = 1.0 / max(1.0, args.update_hz)
    root = Path(icub_pybullet.__file__).resolve().parent
    urdf_path = root / "iCub" / f"{args.urdf}.urdf"

    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
    p.setGravity(0.0, 0.0, -9.81)
    p.setTimeStep(dt_s)

    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF(
        str(urdf_path),
        basePosition=[0.0, 0.0, 0.8],
        baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
        useFixedBase=args.fixed_base,
    )
    joints = joint_name_map(robot_id)
    links = link_name_map(robot_id)
    reset_pose(robot_id, joints)

    camera_sliders = add_camera_controls()
    behavior_sliders = add_behavior_controls()
    joint_sliders = add_joint_controls(robot_id, joints)
    behavior_buttons = DebugButtonGroup("behavior", BEHAVIOR_LABELS, args.initial_mode)
    vision_controller = SimVisionController(args)
    status_text_id = None

    print("Interactive pyCub control panel")
    print(f"URDF: {urdf_path}")
    print("Behavior modes:", ", ".join(f"{k}={v}" for k, v in BEHAVIOR_LABELS.items()))
    print("Use the PyBullet debug sliders on the left side of the GUI.")

    previous_reset = 0.0
    random_behavior = RandomBehavior(args.random_seed)
    step = 0
    try:
        while p.isConnected():
            t_s = step * dt_s
            camera_values = read_values(camera_sliders)
            behavior_values = read_values(behavior_sliders)
            joint_values = read_values(joint_sliders)

            reset_value = behavior_values["reset"]
            if reset_value >= 0.5 and previous_reset < 0.5:
                reset_pose(robot_id, joints)
            previous_reset = reset_value

            pitch_rad = math.radians(behavior_values["base_tilt"])
            p.resetBasePositionAndOrientation(
                robot_id,
                [0.0, 0.0, 0.8],
                p.getQuaternionFromEuler([0.0, pitch_rad, 0.0]),
            )

            mode = behavior_buttons.update()
            targets = behavior_targets(
                mode,
                t_s,
                behavior_values["speed"],
                behavior_values["intensity"],
                joint_values,
                random_behavior,
            )
            max_velocity = 0.45 + 1.8 * behavior_values["speed"]
            for name, target_rad in targets.items():
                set_joint(robot_id, joints, name, target_rad, max_velocity)

            if step % max(1, args.camera_every) == 0:
                apply_camera(robot_id, joints, camera_values)
            if args.show_sensor_camera and mode != 5 and step % max(1, args.sensor_every) == 0:
                draw_sensor_camera(
                    robot_id,
                    links,
                    args.sensor_eye,
                    args.sensor_width,
                    args.sensor_height,
                )
            vision_label = vision_controller.update(robot_id, joints, links, t_s, step)
            if step % max(1, args.camera_every) == 0:
                status = (
                    f"behavior: {mode} {BEHAVIOR_LABELS[mode]} | "
                    f"vision: {vision_label}"
                )
                if status_text_id is not None:
                    p.removeUserDebugItem(status_text_id)
                status_text_id = p.addUserDebugText(
                    status,
                    [0.0, -0.75, 1.65],
                    textColorRGB=[0.05, 0.05, 0.05],
                    textSize=1.25,
                    lifeTime=0,
                )
            p.stepSimulation()
            if args.real_time:
                time.sleep(dt_s)
            step += 1
    finally:
        vision_controller.close()
        if args.show_sensor_camera:
            import cv2

            cv2.destroyAllWindows()
        if p.isConnected():
            p.disconnect()


if __name__ == "__main__":
    main()
