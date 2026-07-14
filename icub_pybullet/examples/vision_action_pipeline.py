"""
Vision-to-action pipeline for pyCub.

Pipeline:
    camera source -> information organizer -> recognizer -> action generator -> pyCub motion

The default path is fully local and offline:
    webcam -> OpenCV organizer -> OpenCV recognizer -> reactive action model

Optional paths:
    synthetic pyCub camera source
    OpenCV DNN/CNN organizer with a supplied model file
    OpenAI API VLM recognizer when OPENAI_API_KEY is available
    local Ollama VLM recognizer using moondream/llava
"""

from __future__ import annotations

import argparse
import ast
import base64
import json
import math
import os
import random
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import icub_pybullet
import numpy as np
import pybullet as p
import pybullet_data
import requests


DEFAULT_UPDATE_HZ = 30.0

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
    "l_shoulder_pitch": -35.0,
    "l_shoulder_roll": 32.0,
    "l_shoulder_yaw": -4.0,
    "l_elbow": 58.0,
}


@dataclass
class FramePacket:
    frame_bgr: np.ndarray
    depth_m: Optional[np.ndarray] = None
    timestamp_s: float = 0.0
    source: str = "unknown"


@dataclass
class Blob:
    label: str
    center_x: float
    center_y: float
    area: float
    confidence: float
    box: tuple[int, int, int, int]
    distance_m: Optional[float] = None


@dataclass
class OrganizedInfo:
    width: int
    height: int
    brightness: float
    motion_score: float
    edge_score: float
    faces: list[Blob] = field(default_factory=list)
    color_blobs: list[Blob] = field(default_factory=list)
    cnn_labels: list[tuple[str, float]] = field(default_factory=list)
    debug_frame: Optional[np.ndarray] = None


@dataclass
class Recognition:
    label: str = "nothing"
    confidence: float = 0.0
    target_x: Optional[float] = None
    target_y: Optional[float] = None
    action_hint: str = "idle"
    source: str = "none"
    summary: str = ""
    distance_m: Optional[float] = None


@dataclass
class RobotCommand:
    neck_yaw: float = 0.0
    neck_pitch: float = 0.0
    neck_roll: float = 0.0
    torso_pitch: float = 0.0
    r_shoulder_pitch: float = math.radians(-35.0)
    r_shoulder_roll: float = math.radians(32.0)
    r_elbow: float = math.radians(58.0)
    l_shoulder_pitch: float = math.radians(-35.0)
    l_shoulder_roll: float = math.radians(32.0)
    l_elbow: float = math.radians(58.0)
    speed: float = 1.0


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def normalized_center(x: float, y: float, width: int, height: int) -> tuple[float, float]:
    nx = clamp((x / max(1, width) - 0.5) * 2.0, -1.0, 1.0)
    ny = clamp((y / max(1, height) - 0.5) * 2.0, -1.0, 1.0)
    return nx, ny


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


def rotation_matrix(quat: tuple[float, float, float, float]) -> np.ndarray:
    return np.array(p.getMatrixFromQuaternion(quat), dtype=float).reshape(3, 3)


class PyCubRobot:
    def __init__(self, urdf: str, fixed_base: bool, dt_s: float, gui: bool = True) -> None:
        root = Path(icub_pybullet.__file__).resolve().parent
        self.urdf_path = root / "iCub" / f"{urdf}.urdf"
        self.client_id = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
        p.setGravity(0.0, 0.0, -9.81)
        p.setTimeStep(dt_s)
        p.resetDebugVisualizerCamera(
            cameraDistance=2.0,
            cameraYaw=45,
            cameraPitch=-20,
            cameraTargetPosition=[0.0, 0.0, 0.85],
        )
        p.loadURDF("plane.urdf")
        self.robot_id = p.loadURDF(
            str(self.urdf_path),
            basePosition=[0.0, 0.0, 0.8],
            baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
            useFixedBase=fixed_base,
        )
        self.joints = joint_name_map(self.robot_id)
        self.links = link_name_map(self.robot_id)
        self.reset_pose()

    def reset_pose(self) -> None:
        for name, deg in MANUAL_JOINTS_DEG.items():
            joint_id = self.joints.get(name)
            if joint_id is not None:
                p.resetJointState(self.robot_id, joint_id, math.radians(deg))

    def set_joint(self, name: str, target_rad: float, velocity: float, force: float = 35.0) -> None:
        joint_id = self.joints.get(name)
        if joint_id is None:
            return
        lower, upper = joint_limits(self.robot_id, joint_id)
        p.setJointMotorControl2(
            self.robot_id,
            joint_id,
            p.POSITION_CONTROL,
            targetPosition=clamp(target_rad, lower, upper),
            force=force,
            maxVelocity=velocity,
        )

    def apply(self, command: RobotCommand, enabled: bool) -> None:
        if not enabled:
            return
        self.set_joint("neck_yaw", command.neck_yaw, command.speed)
        self.set_joint("neck_pitch", command.neck_pitch, command.speed)
        self.set_joint("neck_roll", command.neck_roll, command.speed)
        self.set_joint("torso_pitch", command.torso_pitch, command.speed)
        self.set_joint("r_shoulder_pitch", command.r_shoulder_pitch, command.speed)
        self.set_joint("r_shoulder_roll", command.r_shoulder_roll, command.speed)
        self.set_joint("r_elbow", command.r_elbow, command.speed)
        self.set_joint("l_shoulder_pitch", command.l_shoulder_pitch, command.speed)
        self.set_joint("l_shoulder_roll", command.l_shoulder_roll, command.speed)
        self.set_joint("l_elbow", command.l_elbow, command.speed)

    def step(self) -> None:
        p.stepSimulation()

    def is_alive(self) -> bool:
        return bool(p.isConnected(self.client_id))

    def close(self) -> None:
        if p.isConnected(self.client_id):
            p.disconnect(self.client_id)


class WebcamSource:
    def __init__(self, index: int, width: int, height: int) -> None:
        self.index = index
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open webcam index {index}. Check macOS camera permission for Terminal/Python."
            )

    def read(self) -> Optional[FramePacket]:
        ok, frame = self.cap.read()
        if not ok:
            return None
        return FramePacket(frame_bgr=frame, timestamp_s=time.time(), source=f"webcam:{self.index}")

    def close(self) -> None:
        self.cap.release()


class SyntheticSensorSource:
    def __init__(self, robot: PyCubRobot, eye: str, width: int, height: int) -> None:
        self.robot = robot
        self.eye = eye
        self.width = width
        self.height = height
        self.near = 0.02
        self.far = 5.0

    def _pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        link_id = self.robot.links.get(f"{self.eye}_pupil")
        local_forward = np.array([0.0, 0.0, 1.0])
        local_up = np.array([0.0, -1.0, 0.0])
        local_offset = np.array([0.0, 0.0, 0.04])
        if link_id is None:
            link_id = self.robot.links.get("head")
            local_up = np.array([0.0, 1.0, 0.0])
            local_offset = np.array([0.0, 0.0, 0.10])
        if link_id is None:
            base_pos, base_orn = p.getBasePositionAndOrientation(self.robot.robot_id)
            center = np.array(base_pos, dtype=float) + np.array([0.0, 0.0, 1.2])
            rot = rotation_matrix(base_orn)
        else:
            link_state = p.getLinkState(self.robot.robot_id, link_id, computeForwardKinematics=True)
            center = np.array(link_state[4], dtype=float)
            rot = rotation_matrix(link_state[5])
        eye_pos = center + rot @ local_offset
        return eye_pos, eye_pos + rot @ local_forward, rot @ local_up

    def read(self) -> Optional[FramePacket]:
        eye_pos, target, up = self._pose()
        view = p.computeViewMatrix(eye_pos, target, up)
        projection = p.computeProjectionMatrixFOV(
            fov=70.0,
            aspect=float(self.width) / float(self.height),
            nearVal=self.near,
            farVal=self.far,
        )
        _, _, rgba, depth, _ = p.getCameraImage(
            self.width,
            self.height,
            viewMatrix=view,
            projectionMatrix=projection,
            renderer=p.ER_BULLET_HARDWARE_OPENGL,
        )
        rgb = np.asarray(rgba, dtype=np.uint8).reshape(self.height, self.width, 4)[:, :, :3]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        depth_buffer = np.asarray(depth, dtype=np.float32).reshape(self.height, self.width)
        depth_m = self.far * self.near / (self.far - (self.far - self.near) * depth_buffer)
        return FramePacket(frame_bgr=bgr, depth_m=depth_m, timestamp_s=time.time(), source=f"synthetic:{self.eye}")

    def close(self) -> None:
        return


class OpenCVOrganizer:
    def __init__(self) -> None:
        self.previous_gray: Optional[np.ndarray] = None
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(str(cascade_path)) if cascade_path.exists() else None

    def reset(self) -> None:
        self.previous_gray = None

    def organize(self, packet: FramePacket) -> OrganizedInfo:
        frame = packet.frame_bgr
        height, width = frame.shape[:2]
        debug = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray) / 255.0)
        edges = cv2.Canny(gray, 80, 160)
        edge_score = float(np.mean(edges > 0))

        if self.previous_gray is None:
            motion_score = 0.0
        else:
            diff = cv2.absdiff(gray, self.previous_gray)
            motion_score = float(np.mean(diff) / 255.0)
        self.previous_gray = gray

        faces: list[Blob] = []
        if self.face_cascade is not None:
            detected = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
            for x, y, w, h in detected[:5]:
                area = float(w * h)
                confidence = clamp(area / float(max(1, width * height)) * 10.0, 0.1, 1.0)
                faces.append(Blob("face", x + w / 2.0, y + h / 2.0, area, confidence, (x, y, w, h)))
                cv2.rectangle(debug, (x, y), (x + w, y + h), (60, 220, 60), 2)
                cv2.putText(debug, "face", (x, max(20, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 220, 60), 1)

        color_blobs = self._color_blobs(frame, debug, packet.depth_m)
        return OrganizedInfo(
            width=width,
            height=height,
            brightness=brightness,
            motion_score=motion_score,
            edge_score=edge_score,
            faces=faces,
            color_blobs=color_blobs,
            debug_frame=debug,
        )

    @staticmethod
    def _target_distance(depth_m: Optional[np.ndarray], target_mask: np.ndarray) -> Optional[float]:
        if depth_m is None or depth_m.shape != target_mask.shape:
            return None
        valid = (target_mask > 0) & np.isfinite(depth_m) & (depth_m > 0.02) & (depth_m < 4.95)
        if not np.any(valid):
            return None
        return float(np.median(depth_m[valid]))

    def _color_blobs(
        self,
        frame: np.ndarray,
        debug: np.ndarray,
        depth_m: Optional[np.ndarray],
    ) -> list[Blob]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        masks = {
            "red": (
                cv2.inRange(hsv, (0, 70, 50), (10, 255, 255))
                | cv2.inRange(hsv, (170, 70, 50), (180, 255, 255))
            ),
            "green": cv2.inRange(hsv, (35, 45, 45), (85, 255, 255)),
            "blue": cv2.inRange(hsv, (90, 45, 45), (130, 255, 255)),
        }
        draw_color = {"red": (0, 0, 255), "green": (0, 200, 0), "blue": (255, 0, 0)}
        height, width = frame.shape[:2]
        blobs: list[Blob] = []
        kernel = np.ones((5, 5), np.uint8)
        for label, mask in masks.items():
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(contour))
            if area < 250.0:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            moments = cv2.moments(contour)
            if moments["m00"] == 0:
                continue
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
            confidence = clamp(area / float(max(1, width * height)) * 20.0, 0.1, 1.0)
            target_mask = np.zeros_like(mask)
            cv2.drawContours(target_mask, [contour], -1, 255, thickness=cv2.FILLED)
            distance_m = self._target_distance(depth_m, target_mask)
            blobs.append(Blob(f"{label}_object", cx, cy, area, confidence, (x, y, w, h), distance_m))
            cv2.rectangle(debug, (x, y), (x + w, y + h), draw_color[label], 2)
            distance_label = "" if distance_m is None else f" {distance_m:.2f}m"
            cv2.putText(
                debug,
                f"{label}{distance_label}",
                (x, max(20, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                draw_color[label],
                1,
            )
        return blobs


class CNNOrganizer:
    def __init__(self, model_path: Optional[Path], labels_path: Optional[Path]) -> None:
        self.available = False
        self.net = None
        self.labels: list[str] = []
        if labels_path and labels_path.exists():
            self.labels = labels_path.read_text(encoding="utf-8").splitlines()
        if model_path and model_path.exists():
            self.net = cv2.dnn.readNet(str(model_path))
            self.available = True

    def organize(self, packet: FramePacket) -> list[tuple[str, float]]:
        if not self.available or self.net is None:
            return []
        blob = cv2.dnn.blobFromImage(
            packet.frame_bgr,
            scalefactor=1.0 / 255.0,
            size=(224, 224),
            mean=(0, 0, 0),
            swapRB=True,
            crop=False,
        )
        self.net.setInput(blob)
        output = self.net.forward()
        scores = output.reshape(-1)
        if scores.size == 0:
            return []
        idxs = np.argsort(scores)[-3:][::-1]
        results: list[tuple[str, float]] = []
        for idx in idxs:
            label = self.labels[idx] if idx < len(self.labels) else f"class_{idx}"
            results.append((label, float(scores[idx])))
        return results


class OpenCVRecognizer:
    def recognize(self, info: OrganizedInfo) -> Recognition:
        if info.faces:
            face = max(info.faces, key=lambda b: b.area)
            tx, ty = normalized_center(face.center_x, face.center_y, info.width, info.height)
            return Recognition("face", face.confidence, tx, ty, "look_at", "opencv", "face detected")
        if info.color_blobs:
            blob = max(info.color_blobs, key=lambda b: b.confidence)
            tx, ty = normalized_center(blob.center_x, blob.center_y, info.width, info.height)
            summary = "colored object detected"
            if blob.distance_m is not None:
                summary += f" at {blob.distance_m:.2f} m"
            return Recognition(
                blob.label,
                blob.confidence,
                tx,
                ty,
                "reach_or_look",
                "opencv",
                summary,
                blob.distance_m,
            )
        if info.motion_score > 0.10:
            return Recognition("motion", clamp(info.motion_score * 4.0, 0.0, 1.0), 0.0, 0.0, "orient", "opencv", "motion detected")
        if info.brightness < 0.18:
            return Recognition("dark_scene", 0.7, None, None, "idle", "opencv", "low brightness")
        return Recognition("nothing", 0.0, None, None, "idle", "opencv", "no salient target")


def encode_jpeg_b64(frame_bgr: np.ndarray, quality: int = 70, max_side: int = 768) -> Optional[str]:
    height, width = frame_bgr.shape[:2]
    longest = max(height, width)
    frame = frame_bgr
    if longest > max_side:
        scale = max_side / float(longest)
        frame = cv2.resize(frame, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return base64.b64encode(encoded.tobytes()).decode("utf-8")


def perception_json_prompt(opencv_guess: Recognition) -> str:
    distance = "unknown" if opencv_guess.distance_m is None else f"{opencv_guess.distance_m:.2f} m"
    return (
        "You are the perception model for a simulated humanoid robot. "
        "Return only compact JSON with keys: label, confidence, target_x, target_y, action_hint, summary. "
        "target_x and target_y must be -1..1 image coordinates, or null. "
        "action_hint should be one of idle, look_at, reach_or_look, orient, avoid. "
        f"OpenCV local guess: {opencv_guess.label}, confidence {opencv_guess.confidence:.2f}, distance {distance}."
    )


def parse_vlm_json(text: str, source: str) -> Recognition:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    data: dict[str, Any] = {}
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            try:
                maybe_data = ast.literal_eval(match.group(0))
                if isinstance(maybe_data, dict):
                    data = maybe_data
            except Exception:
                data = {}
    if not data:
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]
        if len(nums) >= 4:
            x1, y1, x2, y2 = nums[:4]
            if all(0.0 <= v <= 1.0 for v in (x1, y1, x2, y2)):
                cx = ((x1 + x2) / 2.0 - 0.5) * 2.0
                cy = ((y1 + y2) / 2.0 - 0.5) * 2.0
                area = max(0.0, (x2 - x1) * (y2 - y1))
                return Recognition(
                    "object_bbox",
                    clamp(0.4 + area, 0.0, 1.0),
                    clamp(cx, -1.0, 1.0),
                    clamp(cy, -1.0, 1.0),
                    "look_at",
                    source,
                    text[:160],
                )
        return Recognition("scene", 0.45, None, None, "look_at", source, text[:160])
    label = str(data.get("label", "scene"))
    confidence = clamp(float(data.get("confidence", 0.5) or 0.0), 0.0, 1.0)
    tx = data.get("target_x")
    ty = data.get("target_y")
    target_x = None if tx is None else clamp(float(tx), -1.0, 1.0)
    target_y = None if ty is None else clamp(float(ty), -1.0, 1.0)
    action_hint = str(data.get("action_hint", "look_at")).lower().replace(" ", "_")
    if action_hint not in {"idle", "look_at", "reach_or_look", "orient", "avoid"}:
        if "reach" in action_hint:
            action_hint = "reach_or_look"
        elif "look" in action_hint:
            action_hint = "look_at"
        elif "avoid" in action_hint:
            action_hint = "avoid"
        else:
            action_hint = "orient"
    summary = str(data.get("summary", text[:160]))
    return Recognition(label, confidence, target_x, target_y, action_hint, source, summary)


class OpenAIVLMRecognizer:
    def __init__(self, model: str, every_n_frames: int, enabled: bool) -> None:
        self.model = model
        self.every_n_frames = max(1, every_n_frames)
        self.enabled = enabled
        self.frame_counter = 0
        self.last = Recognition("nothing", 0.0, None, None, "idle", "vlm_api", "not called yet")
        self.client = None
        if enabled:
            if not os.environ.get("OPENAI_API_KEY"):
                raise RuntimeError("OPENAI_API_KEY is required for --recognizer vlm or hybrid.")
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError("Install the OpenAI SDK: python -m pip install openai") from exc
            self.client = OpenAI(timeout=20.0)

    def recognize(self, packet: FramePacket, opencv_guess: Recognition) -> Recognition:
        if not self.enabled or self.client is None:
            return self.last
        self.frame_counter += 1
        if (self.frame_counter - 1) % self.every_n_frames != 0:
            return self.last

        b64_image = encode_jpeg_b64(packet.frame_bgr, quality=70, max_side=768)
        if b64_image is None:
            return self.last
        prompt = perception_json_prompt(opencv_guess)
        try:
            response = self.client.responses.create(
                model=self.model,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64_image}"},
                        ],
                    }
                ],
            )
            self.last = parse_vlm_json(response.output_text, "vlm_api")
        except Exception as exc:
            self.last = Recognition("vlm_api_error", 0.0, None, None, "idle", "vlm_api", str(exc))
        return self.last


class OllamaVLMRecognizer:
    def __init__(
        self,
        model: str,
        every_n_frames: int,
        enabled: bool,
        ollama_url: str,
    ) -> None:
        self.model = model
        self.every_n_frames = max(1, every_n_frames)
        self.enabled = enabled
        self.ollama_url = ollama_url.rstrip("/")
        self.frame_counter = 0
        self.last = Recognition("nothing", 0.0, None, None, "idle", "vlm_local", "not called yet")
        if enabled:
            self._check_available()

    def _check_available(self) -> None:
        try:
            requests.get(f"{self.ollama_url}/api/tags", timeout=2.0).raise_for_status()
        except Exception as exc:
            raise RuntimeError(
                f"Local Ollama VLM is selected but Ollama is not reachable at {self.ollama_url}. "
                "Start it with: ollama serve"
            ) from exc

    def recognize(self, packet: FramePacket, opencv_guess: Recognition) -> Recognition:
        if not self.enabled:
            return self.last
        self.frame_counter += 1
        if (self.frame_counter - 1) % self.every_n_frames != 0:
            return self.last

        image_b64 = encode_jpeg_b64(packet.frame_bgr, quality=75, max_side=768)
        if image_b64 is None:
            return self.last

        payload = {
            "model": self.model,
            "prompt": perception_json_prompt(opencv_guess),
            "images": [image_b64],
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": 0.1,
                "num_ctx": 2048,
                "num_predict": 180,
            },
        }
        try:
            response = requests.post(f"{self.ollama_url}/api/generate", json=payload, timeout=180.0)
            response.raise_for_status()
            text = str(response.json().get("response", "")).strip()
            if not text:
                self.last = Recognition("vlm_local_empty", 0.0, None, None, "idle", "vlm_local", "empty response")
            else:
                self.last = parse_vlm_json(text, "vlm_local")
        except Exception as exc:
            self.last = Recognition("vlm_local_error", 0.0, None, None, "idle", "vlm_local", str(exc))
        return self.last


class ActionGenerator:
    def __init__(self, model: str, seed: int = 7) -> None:
        self.model = model
        self.rng = random.Random(seed)
        self.next_random_change_s = 0.0
        self.random_command = RobotCommand()

    def command(self, rec: Recognition, t_s: float) -> RobotCommand:
        if self.model == "none":
            return RobotCommand(speed=1.0)
        if self.model == "random":
            return self.random(t_s)

        target_x = 0.0 if rec.target_x is None else rec.target_x
        target_y = 0.0 if rec.target_y is None else rec.target_y
        confidence = clamp(rec.confidence, 0.0, 1.0)
        neck_yaw = math.radians(32.0) * target_x * confidence
        neck_pitch = math.radians(-18.0) * target_y * confidence

        if rec.action_hint == "avoid" or (rec.distance_m is not None and rec.distance_m < 0.25):
            return RobotCommand(
                neck_yaw=-neck_yaw,
                neck_pitch=math.radians(10.0),
                torso_pitch=math.radians(-8.0),
                speed=1.0,
            )

        if self.model == "social":
            wave = math.sin(2.0 * math.pi * 0.8 * t_s)
            interest = confidence if rec.label != "nothing" else 0.0
            return RobotCommand(
                neck_yaw=neck_yaw,
                neck_pitch=neck_pitch,
                torso_pitch=math.radians(3.0 * interest),
                r_shoulder_pitch=math.radians(-42.0 + 18.0 * interest * wave),
                r_shoulder_roll=math.radians(45.0 + 14.0 * interest),
                r_elbow=math.radians(68.0 + 14.0 * interest * wave),
                l_shoulder_pitch=math.radians(-35.0),
                l_shoulder_roll=math.radians(32.0),
                l_elbow=math.radians(58.0),
                speed=1.1,
            )

        if self.model == "reach":
            reach = confidence if rec.action_hint in {"reach_or_look", "look_at"} else 0.0
            side = 1.0 if target_x >= 0 else -1.0
            return RobotCommand(
                neck_yaw=neck_yaw,
                neck_pitch=neck_pitch,
                torso_pitch=math.radians(5.0 * reach),
                r_shoulder_pitch=math.radians(-35.0 + 18.0 * reach * max(0.0, side)),
                r_shoulder_roll=math.radians(32.0 + 18.0 * reach * max(0.0, side)),
                r_elbow=math.radians(58.0 + 20.0 * reach * max(0.0, side)),
                l_shoulder_pitch=math.radians(-35.0 + 18.0 * reach * max(0.0, -side)),
                l_shoulder_roll=math.radians(32.0 + 18.0 * reach * max(0.0, -side)),
                l_elbow=math.radians(58.0 + 20.0 * reach * max(0.0, -side)),
                speed=1.0,
            )

        return RobotCommand(
            neck_yaw=neck_yaw,
            neck_pitch=neck_pitch,
            torso_pitch=math.radians(2.0 * confidence),
            speed=0.9,
        )

    def random(self, t_s: float) -> RobotCommand:
        if t_s >= self.next_random_change_s:
            self.next_random_change_s = t_s + self.rng.uniform(1.2, 3.5)
            self.random_command = RobotCommand(
                neck_yaw=math.radians(self.rng.uniform(-35.0, 35.0)),
                neck_pitch=math.radians(self.rng.uniform(-12.0, 8.0)),
                neck_roll=math.radians(self.rng.uniform(-6.0, 6.0)),
                torso_pitch=math.radians(self.rng.uniform(-8.0, 10.0)),
                r_shoulder_pitch=math.radians(self.rng.uniform(-55.0, -18.0)),
                r_shoulder_roll=math.radians(self.rng.uniform(18.0, 75.0)),
                r_elbow=math.radians(self.rng.uniform(45.0, 95.0)),
                l_shoulder_pitch=math.radians(self.rng.uniform(-55.0, -18.0)),
                l_shoulder_roll=math.radians(self.rng.uniform(18.0, 75.0)),
                l_elbow=math.radians(self.rng.uniform(45.0, 95.0)),
                speed=self.rng.uniform(0.5, 1.4),
            )
        return self.random_command


def combine_recognition(mode: str, local: Recognition, vlm: Recognition) -> Recognition:
    if mode == "opencv":
        return local
    if mode == "vlm":
        return vlm
    if mode == "hybrid":
        if vlm.source in {"vlm_api", "vlm_local"} and not vlm.label.endswith("_error") and vlm.label != "nothing" and vlm.confidence >= 0.35:
            return vlm
        return local
    return Recognition()


def ensure_ollama_running(ollama_url: str, auto_start: bool) -> None:
    url = ollama_url.rstrip("/")
    try:
        requests.get(f"{url}/api/tags", timeout=2.0).raise_for_status()
        return
    except Exception:
        if not auto_start:
            raise
    try:
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Ollama command was not found. Install Ollama or use VLM provider api.") from exc
    for _ in range(20):
        time.sleep(0.5)
        try:
            requests.get(f"{url}/api/tags", timeout=2.0).raise_for_status()
            return
        except Exception:
            continue
    try:
        subprocess.run(["brew", "services", "start", "ollama"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        pass
    for _ in range(20):
        time.sleep(0.5)
        try:
            requests.get(f"{url}/api/tags", timeout=2.0).raise_for_status()
            return
        except Exception:
            continue
    raise RuntimeError(f"Could not start Ollama at {url}. Try running `ollama serve` manually.")


def annotate_debug(frame: np.ndarray, info: OrganizedInfo, rec: Recognition, command_enabled: bool) -> np.ndarray:
    debug = info.debug_frame.copy() if info.debug_frame is not None else frame.copy()
    lines = [
        f"recognition: {rec.label} {rec.confidence:.2f} [{rec.source}]",
        f"hint: {rec.action_hint} action={'on' if command_enabled else 'off'}",
        f"brightness={info.brightness:.2f} motion={info.motion_score:.2f} edges={info.edge_score:.2f}",
        rec.summary[:90],
    ]
    for idx, line in enumerate(lines):
        y = 22 + idx * 22
        cv2.putText(debug, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 3)
        cv2.putText(debug, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1)
    if rec.target_x is not None and rec.target_y is not None:
        x = int((rec.target_x / 2.0 + 0.5) * info.width)
        y = int((rec.target_y / 2.0 + 0.5) * info.height)
        cv2.drawMarker(debug, (x, y), (0, 255, 255), cv2.MARKER_CROSS, 30, 2)
    return debug


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="External/synthetic vision recognition-to-action pipeline for pyCub.")
    parser.add_argument("--source", choices=["webcam", "synthetic"], default="webcam")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--update-hz", type=float, default=DEFAULT_UPDATE_HZ)
    parser.add_argument("--urdf", choices=["simple", "full"], default="simple")
    parser.add_argument("--fixed-base", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sensor-eye", choices=["l_eye", "r_eye"], default="l_eye")

    parser.add_argument(
        "--organizer",
        choices=["opencv", "opencv+cnn", "none"],
        default="opencv",
        help="Information organization stage.",
    )
    parser.add_argument("--cnn-model", type=Path, default=None, help="Optional OpenCV DNN/CNN model, e.g. ONNX.")
    parser.add_argument("--cnn-labels", type=Path, default=None)

    parser.add_argument("--recognizer", choices=["opencv", "vlm", "hybrid", "none"], default="opencv")
    parser.add_argument("--vlm-provider", choices=["api", "local"], default="api")
    parser.add_argument("--vlm-model", default=os.environ.get("OPENAI_VLM_MODEL", "gpt-5.5"))
    parser.add_argument("--local-vlm-model", default=os.environ.get("OLLAMA_VLM_MODEL", "moondream:latest"))
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", "http://localhost:11434"))
    parser.add_argument("--ollama-auto-start", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vlm-every", type=int, default=90)

    parser.add_argument("--action-model", choices=["reactive", "social", "reach", "random", "none"], default="reactive")
    parser.add_argument("--random-seed", type=int, default=7)
    parser.add_argument("--disable-robot-action", action="store_true")
    parser.add_argument("--show-vision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--real-time", action="store_true")
    parser.add_argument("--max-runtime-s", type=float, default=0.0, help="0 means run until closed.")
    return parser.parse_args()


def build_source(args: argparse.Namespace, robot: PyCubRobot):
    if args.source == "synthetic":
        return SyntheticSensorSource(robot, args.sensor_eye, args.width, args.height)
    return WebcamSource(args.camera_index, args.width, args.height)


def main() -> None:
    args = parse_args()
    dt_s = 1.0 / max(1.0, args.update_hz)
    robot = PyCubRobot(args.urdf, fixed_base=args.fixed_base, dt_s=dt_s, gui=True)
    random_mode = args.action_model == "random"
    source = None if random_mode else build_source(args, robot)
    organizer = OpenCVOrganizer()
    cnn = CNNOrganizer(args.cnn_model, args.cnn_labels) if args.organizer == "opencv+cnn" else None
    local_recognizer = OpenCVRecognizer()
    vlm_enabled = (not random_mode) and args.recognizer in {"vlm", "hybrid"}
    if vlm_enabled and args.vlm_provider == "local":
        ensure_ollama_running(args.ollama_url, args.ollama_auto_start)
        vlm_recognizer = OllamaVLMRecognizer(
            args.local_vlm_model,
            args.vlm_every,
            vlm_enabled,
            args.ollama_url,
        )
    else:
        vlm_recognizer = OpenAIVLMRecognizer(args.vlm_model, args.vlm_every, vlm_enabled)
    action_generator = ActionGenerator(args.action_model, seed=args.random_seed)
    action_enabled = not args.disable_robot_action and args.action_model != "none"

    print("pyCub vision-action pipeline")
    print(f"source={'none' if random_mode else args.source} organizer={args.organizer} recognizer={args.recognizer} action={args.action_model}")
    print(f"robot_action={'on' if action_enabled else 'off'} urdf={robot.urdf_path}")
    if random_mode:
        print("Random action mode is autonomous: camera input, organizer, recognizer, and VLM calls are not used.")
    if args.organizer == "opencv+cnn" and (cnn is None or not cnn.available):
        print("CNN organizer selected, but no usable --cnn-model was supplied; continuing with OpenCV features.")
    if args.recognizer in {"vlm", "hybrid"}:
        model_name = args.local_vlm_model if args.vlm_provider == "local" else args.vlm_model
        print(f"VLM provider={args.vlm_provider} model={model_name}; called every {args.vlm_every} frames.")
    print("Press q in the vision window or close the PyBullet GUI to stop.")

    start = time.time()
    step = 0
    try:
        while robot.is_alive():
            if random_mode:
                command = action_generator.command(Recognition("random", 1.0, None, None, "idle", "random"), step * dt_s)
                robot.apply(command, action_enabled)
                robot.step()
                if args.real_time:
                    time.sleep(dt_s)
                if args.max_runtime_s > 0 and time.time() - start >= args.max_runtime_s:
                    break
                step += 1
                continue

            assert source is not None
            packet = source.read()
            if packet is None:
                robot.step()
                continue

            if args.organizer == "none":
                h, w = packet.frame_bgr.shape[:2]
                info = OrganizedInfo(w, h, 0.0, 0.0, 0.0, debug_frame=packet.frame_bgr.copy())
            else:
                info = organizer.organize(packet)
                if cnn is not None:
                    info.cnn_labels = cnn.organize(packet)

            local = local_recognizer.recognize(info)
            vlm = vlm_recognizer.recognize(packet, local) if vlm_enabled else Recognition()
            rec = combine_recognition(args.recognizer, local, vlm)
            command = action_generator.command(rec, step * dt_s)
            robot.apply(command, action_enabled)
            robot.step()

            if args.show_vision:
                debug = annotate_debug(packet.frame_bgr, info, rec, action_enabled)
                cv2.imshow("pyCub vision pipeline", debug)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if args.real_time:
                time.sleep(dt_s)
            if args.max_runtime_s > 0 and time.time() - start >= args.max_runtime_s:
                break
            step += 1
    finally:
        if source is not None:
            source.close()
        cv2.destroyAllWindows()
        robot.close()


if __name__ == "__main__":
    main()
