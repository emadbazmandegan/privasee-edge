# Run PrivaSee on a Raspberry Pi

[Overview](../README.md) · [Benchmark setup](../benchmarks/vizwiz/POLICIES.md)

The hardware path targets a Raspberry Pi 5 with a Hailo-10H, a camera, an ALSA microphone and speakers. The reference setup uses a Pi camera. USB camera selection is shown below. The [CPU demo](../README.md#try-the-demo) can run independently.

## Prepare the device

Use a 64-bit Raspberry Pi OS installation with a Python 3.11–3.13 interpreter that can import the installed HailoRT bindings. Match the accelerator firmware, runtime, GenAI bindings and compiled model files to the board. The repository does not install device drivers.

| Component | What to supply |
| --- | --- |
| Hailo-10H | HailoRT, `hailo_platform` and `hailo_platform.genai` |
| Vision | `vision/models/hef/qwen2_vl_2b_instruct.hef` and `vision/models/hef/yolov11n.hef` |
| Optional text recognition | `vision/models/hef/ocr_det.hef` and `vision/models/hef/ocr.hef` |
| Camera | Picamera2 for a Pi camera, or a USB camera accessible to OpenCV |
| Speech recognition | Parakeet TDT 0.6B v2 ONNX files in `stt/models/parakeet-tdt-0.6b-v2-onnx/` |
| Speech output | Piper executable on `PATH` and the voice files `en_US-amy-low.onnx` and `en_US-amy-low.onnx.json` in `~/.local/share/piper/voices/` |
| Audio | `arecord` and `aplay` from ALSA utilities |

Create the environment on the device. System packages make the vendor Python bindings and Picamera2 available to the app.

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt "onnx-asr[cpu,hub]"
```

Install the model assets before disconnecting the device. The hardware command uses a local speech directory explicitly. Enabling optional voice activity detection may require downloading an additional model.

## Check the device

From the repository root, check each dependency before starting a capture.

```bash
hailortcli fw-control identify
python -c 'import cv2, onnx_asr, hailo_platform.genai'
python -c 'import picamera2'  # Pi camera only
arecord -l
aplay -l
command -v piper
./apps/privasee demo
```

First isolate vision inference. The following command uses the sample image, a fixed question and terminal output. It loads the hardware model.

```bash
./apps/privasee headless -- --once \
  --runtime-mode hardware --image-source demo \
  --stt-backend mock --tts-backend stdout
```

Next, start the interactive loop. Press Enter to capture a frame, then ask a question during the four-second recording window. Type `q` and press Enter to release the device and exit.

```bash
./apps/privasee headless -- \
  --runtime-mode hardware \
  --image-source smart-camera --smart-camera-type rpi --smart-camera-source rpi \
  --stt-backend parakeet_onnx_asr \
  --stt-model-path stt/models/parakeet-tdt-0.6b-v2-onnx \
  --mic-duration 4 \
  --tts-backend piper --tts-voice amy-low
```

- For USB capture, replace the camera options with `--smart-camera-type usb --smart-camera-source 0`.
- To choose ALSA devices, set `--mic-device` and `--tts-speaker-device` from the device listings.
- To specify another voice, pass `--tts-model-path` pointing to the ONNX file. Its companion JSON must sit beside it. Set `--tts-piper-bin` if Piper is outside `PATH`.
- To use the local UI, replace `headless` with `ui` in the interactive command. The microphone and camera belong to the machine running the server. The browser never asks for device permissions.
- For the full option list, run `./apps/privasee headless -- --help`. The separate `./apps/privasee list` command shows profiles for the continuous detection pipeline.

A successful device check includes a live camera frame, a recognizable transcript, a relevant spoken answer and a second successful cycle. Verify that the board can restart after a normal shutdown. Automated CI covers the CPU path and simulated adapters only.

## Data handling

| Input | Default handling in the app |
| --- | --- |
| Demo question | Temporary silent WAV and a fixed transcript. No microphone access. |
| Live question | One temporary WAV, replaced on each capture. Normal shutdown removes the directory. `--mic-output-dir` explicitly saves timestamped recordings. |
| Uploaded image | Sent to the local server. The last successful upload or file preview stays in memory until the next processed cycle or shutdown. |
| Transcript and answer | Visible in the terminal and local API response. Treat logs and screenshots as sensitive. |
| Research runs | Checkpoints can contain questions, labels, predictions and local paths. Keep them in the ignored benchmark directories. |

Use the loopback default `127.0.0.1`. The UI shares one runner and one preview across clients and has no user isolation. Avoid exposing it to a network. A crash can leave temporary audio behind. The optional face database stores records locally, so keep that directory private.

For live trials, obtain consent from the people whose images or voices you capture. Review retained files before sharing any run. The [numeric export](../benchmarks/vizwiz/export_votes.py) is intended for publishing aggregate evidence without reproducing participant content.
