# pyCub Sim Control Center

## Start

Use the integrated PyBullet Sim:

```bash
conda activate pycub310
cd /Users/yuta/research/pyCub
python icub_pybullet/examples/interactive_control_panel.py --real-time
```

Everything is controlled from the Sim's left-side Debug Parameters panel.

The Sim starts with `vision source: synthetic eye` and `vision preview: on`, so the RGB and
metric Depth windows open automatically. Use `--no-show-sensor-camera` to start without them.

The `Robotics Control > Physics Server` tree is a PyBullet internal menu. It is not the pyCub control UI.

## Sim Controls

- `behavior: 0 manual sliders`
- `behavior: 1 idle breathing`
- `behavior: 2 look around`
- `behavior: 3 arm wave`
- `behavior: 4 whole body tilt`
- `behavior: 5 random autonomous`
- `vision source: off`
- `vision source: webcam`
- `vision source: synthetic eye`
- `vision recognizer: opencv`
- `vision recognizer: local VLM`
- `vision recognizer: API VLM`
- `vision recognizer: hybrid local`
- `vision recognizer: hybrid API`
- `vision action: reactive`
- `vision action: social`
- `vision action: reach`
- `vision action: none`
- `vision preview: on`
- `vision preview: off`

The usual camera and joint controls are also in the same Debug Parameters panel.

## Vision And VLM Flow

1. `vision source` acquires an RGB frame from the synthetic eye or Mac camera.
2. OpenCV organizes brightness, motion, edges, faces, and colored objects.
3. `vision recognizer` produces a label, confidence, target position, and action hint.
4. `vision action` converts that result into neck, torso, and arm targets.

Recognizer choices:

- `opencv`: fast local recognition only.
- `local VLM`: Ollama `moondream:latest` only.
- `API VLM`: OpenAI Responses API only; requires `OPENAI_API_KEY`.
- `hybrid local` / `hybrid API`: uses VLM when it returns a usable result with confidence at least 0.35, otherwise falls back to OpenCV.

OpenCV recognition runs every `--vision-every 15` control loops. VLM inference is intentionally
slower and runs every `--vlm-every 90` recognition calls; the previous VLM result is reused between
calls. Synthetic vision provides RGB and metric depth. A normal Mac webcam is monocular, so it
provides RGB only and the Depth window closes when `vision source: webcam` is selected.

## Local OpenCV Preset

Click these buttons in the Sim:

- `vision source: webcam`
- `vision recognizer: opencv`
- `vision action: social`
- `vision preview: on`

This uses the PC camera, extracts face/color/motion features, recognizes a salient target, and turns the robot's head/body toward it.
On macOS, allow Camera access for the application used to launch Python in System Settings > Privacy & Security > Camera.

## Local VLM

Click:

- `vision source: webcam`
- `vision recognizer: hybrid local`
- `vision action: social`

Local VLM uses Ollama, matching `/Users/yuta/research/B1/b1_eyes`. Defaults:

- `--local-vlm-model moondream:latest`
- `--ollama-url http://127.0.0.1:11434`

The Sim tries to start Ollama if needed.

For a richer but slower local VLM:

```bash
python icub_pybullet/examples/interactive_control_panel.py --real-time --local-vlm-model llava:latest
```

## API VLM

Set the key before launching:

```bash
export OPENAI_API_KEY="..."
python icub_pybullet/examples/interactive_control_panel.py --real-time
```

Then click:

- `vision source: webcam`
- `vision recognizer: hybrid API`
- `vision action: social`

## Synthetic Camera

Click `vision source: synthetic eye` and keep `vision preview: on` selected. The RGB and metric Depth windows use the same rendered frame, and the default scene includes red, green, and blue targets in front of the robot.

For true eye links:

```bash
python icub_pybullet/examples/interactive_control_panel.py --real-time --urdf full --sensor-eye l_eye
```

`simple.urdf` does not include real eye links, so the synthetic source falls back to a head-mounted virtual camera.

## Random Autonomous Mode

Click `behavior: 5 random autonomous`. Camera acquisition, recognition, VLM calls, and preview windows are automatically suspended until another behavior is selected.

## Performance Notes

The slow parts are camera rendering, VLM calls, and high-frequency Python control loops. Defaults are reduced to practical rates:

- `--update-hz 60`
- `--camera-every 4` (about 20-25 camera-control polls per second on the tested Mac)
- `--control-every 12` (about 7-10 behavior-control polls per second)
- `--preview-every 6`
- `--vision-every 15`

The main view camera is only updated after a slider value changes. On macOS, the Sim uses PyBullet's real-time Physics Server without Python `sleep`, because sleeping between Debug Parameter reads causes long Metal GUI synchronization stalls.

For a lighter run:

```bash
python icub_pybullet/examples/interactive_control_panel.py --real-time --update-hz 30 --vision-every 30
```
