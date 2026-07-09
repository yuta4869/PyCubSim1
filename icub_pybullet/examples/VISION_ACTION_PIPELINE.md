# pyCub Sim Control Center

## Start

Use the integrated PyBullet Sim:

```bash
conda activate pycub310
cd /Users/yuta/research/pyCub
python icub_pybullet/examples/interactive_control_panel.py --real-time
```

Everything is controlled from the Sim's left-side Debug Parameters panel.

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

The usual camera and joint controls are also in the same Debug Parameters panel.

## Local OpenCV Preset

Click these buttons in the Sim:

- `vision source: webcam`
- `vision recognizer: opencv`
- `vision action: social`

This uses the PC camera, extracts face/color/motion features, recognizes a salient target, and turns the robot's head/body toward it.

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

Click `vision source: synthetic eye`.

For true eye links:

```bash
python icub_pybullet/examples/interactive_control_panel.py --real-time --urdf full --sensor-eye l_eye
```

`simple.urdf` does not include real eye links, so the synthetic source falls back to a head-mounted virtual camera.

## Random Autonomous Mode

Click:

- `behavior: 5 random autonomous`
- `vision source: off`

In random mode, the optional sensor camera display is intentionally not updated.

## Performance Notes

The slow parts are camera rendering, VLM calls, and high-frequency Python control loops. Defaults are reduced to practical rates:

- `--update-hz 60`
- `--sensor-every 12`
- `--camera-every 4`
- `--vision-every 15`

For a lighter run:

```bash
python icub_pybullet/examples/interactive_control_panel.py --real-time --update-hz 30 --vision-every 30
```
