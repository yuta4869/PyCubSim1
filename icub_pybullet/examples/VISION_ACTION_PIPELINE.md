# pyCub Sim Control Center

## Start

Use the integrated PyBullet Sim:

```bash
conda activate pycub310
cd /Users/yuta/research/pyCub
python icub_pybullet/examples/interactive_control_panel.py
```

Everything is controlled from the Sim's left-side Debug Parameters panel.

The Sim starts with `vision source: synthetic eye` and `vision preview: on`, so the RGB and
metric Depth windows open automatically. Use `--no-show-sensor-camera` to start without them.
`vision action: none` is the startup default: recognition and previews run, but perception does not
move the robot until `reactive`, `social`, or `reach` is selected.

The `Robotics Control > Physics Server` tree is a PyBullet internal menu. It is not the pyCub control UI.

## Sim Controls

- `behavior: 0 manual sliders`
- `behavior: 1 idle breathing`
- `behavior: 2 look around`
- `behavior: 3 arm wave`
- `behavior: 4 whole body tilt`
- `behavior: 5 random autonomous`
- `reset pose`
- `scene table: off/on`
- `scene object: none/red ball/red cube/green cube/blue cube/all objects`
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

Mouse and trackpad camera controls:

- `Option`/`Control` + primary-button drag: orbit.
- `Shift` + primary-button drag: pan.
- Two-finger scroll or mouse wheel: zoom.

Pointer movement is read back from the real PyBullet camera. Changing a camera slider therefore
updates only that field instead of restoring every old slider value. Use
`--mouse-move-sensitivity 0.4` and `--mouse-wheel-sensitivity 0.03` to tune the startup sensitivity.

The behavior model creates the base joint pose. A selected vision action overlays only the joints
it owns: `reactive` owns the neck and torso, while `social` and `reach` also own the arm joints.
Selecting `vision action: none`, `vision source: off`, or random behavior clears that overlay and
immediately restores the selected behavior pose.

The full model contains many finger, leg, and eye joints that are not exposed as manual sliders.
They are held at their neutral pose so gravity cannot make the fingers curl or jitter on startup.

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

OpenCV recognition runs every `--vision-every 15` control loops. VLM inference runs on a background
worker so Local/API latency does not stop the simulator. It is intentionally
slower and runs every `--vlm-every 90` recognition calls; the previous VLM result is reused between
calls. Synthetic vision provides RGB and metric depth through the same frame packet. OpenCV uses the
depth pixels inside a detected colored object to estimate its distance; a target closer than 0.25 m
triggers the action model's avoidance pose. A normal Mac webcam is monocular, so it provides RGB only
and the Depth window closes when `vision source: webcam` is selected.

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

Click `vision source: synthetic eye` and keep `vision preview: on` selected. The RGB and metric Depth
windows use the same rendered frame. The default scene uses the official pyCub table mesh and a red
ball. Use the `scene table` and `scene object` buttons to select an empty scene, one target, or all
targets; the main Sim and synthetic-eye render update together. The default `eyes_tilt` is -28 degrees
so the table and object are visible without tilting the robot's whole head. The ground is neutral gray
instead of the PyBullet blue checker texture, because the OpenCV color detector would otherwise treat
the floor itself as a high-confidence blue object.

The full official robot with true eye links is now the default. For the lighter simplified model:

```bash
python icub_pybullet/examples/interactive_control_panel.py --real-time --urdf simple
```

`simple.urdf` does not include real eye links, so the synthetic source falls back to a head-mounted virtual camera.

## Official Image Versus Integrated Sim

The official README image is rendered by pyCub's Open3D `Visualizer`, while this integrated control
center renders physics and controls in PyBullet's GUI. The official image can also show tactile-skin
point clouds that PyBullet does not draw. This Sim now uses the same `full.urdf`, official table mesh,
red ball, floor-level robot placement, and a similar front camera composition. Exact pixel-for-pixel
matching would require opening the separate Open3D visualizer and would no longer keep every control
inside the Sim window.

## Random Autonomous Mode

Click `behavior: 5 random autonomous`. Camera acquisition, recognition, VLM calls, and preview windows
are automatically suspended until another behavior is selected. Entering and leaving this mode also
invalidates queued perception results, so a response captured before random mode cannot control the robot later.

## Performance Notes

The slow parts are camera rendering, JPEG/depth transfer, VLM calls, and PyBullet Debug Parameter reads.
The worker keeps only the newest requested camera state, and the VLM runs off the control thread. The
frequency options below are loop divisors rather than guaranteed wall-clock rates:

- `--update-hz 60`
- `--camera-every 4`
- `--control-every 12`
- `--preview-every 6`
- `--vision-every 15`

The main view camera is only updated after a slider value changes. On macOS, the Sim uses PyBullet's real-time Physics Server without Python `sleep`, because sleeping between Debug Parameter reads causes long Metal GUI synchronization stalls.

For a lighter run:

```bash
python icub_pybullet/examples/interactive_control_panel.py \
  --vision-width 240 --vision-height 180 \
  --camera-every 8 --control-every 24 --preview-every 12 --vision-every 30
```

Run control and camera-state regression tests with:

```bash
python -m unittest discover -s tests -v
```

If PyBullet temporarily reports `Failed to read parameter`, the Sim keeps the previous control value
and continues. This can occur on macOS while the same-thread OpenGL GUI is creating or removing Debug
Parameters; it is no longer treated as a fatal simulator error.
