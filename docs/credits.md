# Credits and dependencies

[PrivaSee overview](../README.md) · [Evaluation method](../benchmarks/vizwiz/POLICIES.md)

- **VizWiz.** Danna Gurari et al., [VizWiz Grand Challenge: Answering Visual Questions from Blind People](https://openaccess.thecvf.com/content_cvpr_2018/html/Gurari_VizWiz_Grand_Challenge_CVPR_2018_paper.html), CVPR 2018. The [VizWiz VQA project](https://vizwiz.org/tasks-and-datasets/vqa/) supplies the annotations and evaluation tools. The prediction normalization rules and contraction spellings in [scoring.py](../benchmarks/vizwiz/scoring.py) follow Qing Li’s VizWiz Python API, `vqaEvaluation/vqaEval.py`. The code simplifies the leave-one-out calculation for ten annotations.
- **Vision.** The hardware implementation uses Qwen2-VL-2B-Instruct with HailoRT. Optional strategies use YOLO11n, text detection and recognition, or the SigLIP2 image encoder. The project does not redistribute model weights or accelerator binaries.
- **Speech.** The device path uses NVIDIA Parakeet TDT through `onnx-asr` and Piper for speech synthesis. Voices and model files are separate downloads.
- **Software.** OpenCV and NumPy handle CPU image processing. FastAPI and Uvicorn serve the local interface. The optional benchmark tools use PyArrow for Parquet data.

The harbour illustration is a synthetic demo fixture. The numeric benchmark export contains derived counts and timings. Check the terms of each external dataset, model, voice and runtime before redistributing any of those assets.
