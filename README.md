![PrivaSee — offline visual question answering on Raspberry Pi 5 and Hailo-10H](docs/assets/privasee.svg)

[![CI](https://github.com/emadbazmandegan/privasee-edge/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/emadbazmandegan/privasee-edge/actions/workflows/ci.yml)
**Python 3.11–3.13** &nbsp; · &nbsp; [Try the demo](#try-the-demo) &nbsp; · &nbsp; [Hardware guide](docs/hardware.md) &nbsp; · &nbsp; [Evaluation](#what-helped-on-vizwiz) &nbsp; · &nbsp; [Methods](benchmarks/vizwiz/POLICIES.md)

**PrivaSee** is a voice-controlled visual assistant for blind and low-vision users. Ask a question about a scene, and a Raspberry Pi captures a frame, transcribes the question and speaks a short answer. With the models installed, the device can do all three offline.

The engineering question behind this prototype was whether a small vision-language model could give more useful answers with extra clues from object detection, text recognition or image retrieval. On 1,000 VizWiz questions, **OCR nearly doubled how often the system answered**, while direct inference had the highest overall score.

## Try the demo

Use Python 3.11–3.13 on macOS or Linux. The demo needs no model downloads, camera, microphone or accelerator.

```bash
git clone https://github.com/emadbazmandegan/privasee-edge.git
cd privasee-edge
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./apps/privasee demo
```

The terminal processes the included [harbour scene](examples/scenes/harbour.png) and exits. For an interactive preview, run `./apps/privasee ui`, open [127.0.0.1:8000](http://127.0.0.1:8000) and select **Run demo**. Try a different image and compare the stage timings.

> **What runs locally?** The CPU demo uses a fixed question and computes lighting, edge density and dimensions with OpenCV. It exercises image capture, orchestration, timing and output. Semantic answers and live speech require the [hardware setup](docs/hardware.md).

## How a question becomes an answer

![A camera frame and a Parakeet speech transcript enter Qwen2-VL-2B on the Hailo-10H. Piper speaks the result.](docs/assets/architecture.svg)

The [cycle runner](apps/runtime/pipeline.py) coordinates one question at a time. The [web app](apps/runtime/web_app.py) and [terminal](apps/runtime/headless_app.py) share that runner. It warms the models at startup, times each stage separately and queues speech for playback. A [separate worker](apps/runtime/experiment1_worker.py) runs the experimental prompts so the app can release the accelerator before switching strategies.

## What helped on VizWiz?

The experiment used **Qwen2-VL-2B-Instruct** on a Raspberry Pi 5 with a Hailo-10H. Each strategy saw the same 678 answerable and 322 unanswerable questions three times. Predictions agreed across repeats. The table reports one score per question and averages the three timings.

| Strategy | Overall | Answerable | Unanswerable | Answered | Mean VLM time |
| :-- | --: | --: | --: | --: | --: |
| A · Direct | 54.54% | 33.10% | 99.69% | 66 | 1,591 ms |
| B · YOLO objects | 50.64% | 29.82% | 94.47% | 208 | 1,645 ms |
| C · OCR text | 54.17% | 33.29% | 98.14% | 127 | 1,581 ms |
| D · SigLIP2 cues | 53.11% | 31.87% | 97.83% | 114 | 1,588 ms |
| Always abstain | 53.58% | 31.53% | 100.00% | 0 | — |

**Answered** counts predictions other than `unanswerable` after post-processing, out of 1,000. **Mean VLM time** measures the model call alone. It excludes speech, image capture and the cost of producing extra clues.

The baseline explains why the headline score needs context. VizWiz gives partial credit when annotators disagree, including when some mark an answerable image as unanswerable. Direct inference beat always abstaining by only **0.96 percentage points** and abstained on 934 questions. OCR improved the score on 27 questions, hurt it on 35 and tied on 938. The next experiment should measure answer quality at matched response rates.

### Replay the table

```bash
python3 benchmarks/vizwiz/replay.py
```

This uses only the standard library and [numeric results](benchmarks/vizwiz/results/votes.csv). The scores were recomputed from archived predictions using ten leave-one-out votes and checked against the VizWiz reference evaluator. These results cover a validation subset. See the [sampling, scoring and replication notes](benchmarks/vizwiz/POLICIES.md) for the full method and limitations.

## Develop and test

```bash
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

[CI](.github/workflows/ci.yml) runs the CPU demo, test suite and score replay on Linux across three Python versions. It checks that the README table matches the recorded votes. Hardware integration needs a separate [device check](docs/hardware.md#check-the-device).

| Area | Where to start |
| --- | --- |
| Image sources, local UI and request lifecycle | [apps/runtime](apps/runtime/) |
| Camera, object alerts, OCR and visual question answering | [orchestration/pipeline](orchestration/pipeline/) |
| Speech input and output adapters | [stt](stt/) and [tts](tts/) |
| Caption experiments | [vision/tools](vision/tools/) |
| Sampling, inference strategies and scoring | [benchmarks/vizwiz](benchmarks/vizwiz/) |

## Data and limitations

PrivaSee is a research prototype. It can miss objects, misread text or decline answerable questions. Its performance as a mobility or safety aid has not been established.

The local UI has no authentication. Keep it on loopback. The app retains the last preview in memory and uses temporary audio by default. See [data handling](docs/hardware.md#data-handling) before using personal images or recordings. The repository excludes model weights, raw VizWiz samples, recordings and face records.

The evaluation uses [VizWiz VQA](https://vizwiz.org/tasks-and-datasets/vqa/) by Gurari et al. See [credits and dependencies](docs/credits.md) for the reference evaluator, models and other components.
