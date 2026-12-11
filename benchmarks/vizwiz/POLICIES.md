# Does extra visual context help?

[Results table](../../README.md#what-helped-on-vizwiz) · [Replay](replay.py) · [Scorer](scoring.py) · [Hardware](../../docs/hardware.md)

Each strategy sends an image and a question to the same Qwen2-VL-2B-Instruct model on Hailo-10H. The [prompt builder](pipeline/hailo_models.py) asks for a brief answer and lets the model say it is unsure. Strategies B–D add one kind of hint and instruct the model to use it only when relevant.

| Strategy | Input added to the question | Score change vs A | Higher / tied / lower by question |
| --- | --- | ---: | ---: |
| A · Direct | None | — | — |
| B · YOLO | Object labels from YOLO11n | −3.90 pp | 20 / 900 / 80 |
| C · OCR | Text from detection and recognition | −0.37 pp | 27 / 938 / 35 |
| D · SigLIP2 | Visual cues retrieved from a phrase bank | −1.43 pp | 18 / 941 / 41 |

One percentage point is one unit on the 0–100 scale. The counts compare scores on exactly the same images. OCR came closest to direct inference and produced 61 more responses. Its model call averaged about 10 ms less, but the timing excludes OCR. This comparison cannot establish an end-to-end speed advantage.

## Design

- **Sample.** The [selector](select_vizwiz_val_sample.py) draws 1,000 of 4,319 VizWiz validation questions using proportional allocation and seeded ordering (`20260309`). Strata combine answerability, likely text presence and blur. Text presence uses question cues or filtered OCR regions. Blur uses a split on log Laplacian variance.
- **Runs.** Each strategy used five unscored warmup calls and three measured passes over the same 1,000 questions. The 12,000 measured predictions represent 1,000 distinct questions. Each strategy produced identical scored text across repeats for each question.
- **Timing.** The [direct backend](pipeline/direct_qa_backend.py) measures the call to the vision-language model. For the table, average three runs per question and then average the 1,000 question means. Speech, camera capture, model loading and context extraction are outside that timer.
- **Post-processing.** The [runner](vizwiz_official_bench.py) maps empty responses, uncertainty phrases, selected model disclaimers and likely corrupt strings to `unanswerable`. This includes a non-ASCII character threshold. That English-oriented heuristic can suppress legitimate answers and should be revisited before multilingual use.
- **Limitations.** These are descriptive comparisons on a validation subset. Repeating deterministic predictions measures timing variation but adds no independent questions. No user study or full test-set evaluation is implied.

## Scoring and the abstention baseline

The [VizWiz VQA Python evaluator](https://vizwiz.org/tasks-and-datasets/vqa/) normalizes the prediction and compares it with ten original annotations. For each annotator, hold out that vote, count matching answers among the other nine, divide by three and cap at one. The question score is the mean of all ten folds.

| Matches among ten annotations | 0 | 1 | 2 | 3 | 4–10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Question score | 0 | 0.3 | 0.6 | 0.9 | 1 |

An earlier calculation normalized both sides and applied a single capped match count. It gave 56.03% for direct inference. The corrected **54.54%** comes from rescoring existing predictions, checked against the reference evaluator with original validation labels across all 12,000 rows. The [tests](../../tests/test_scoring.py) exercise every possible vote count.

Some questions labelled answerable still have several annotators who voted `unanswerable`. Always returning that word earns **53.58%** on this sample. Strategy A provided another response on only **66** questions. The most useful next comparison would hold the response rate constant and measure accuracy among the questions actually answered.

## Replay without the dataset

```bash
python3 benchmarks/vizwiz/replay.py
```

[The numeric table](results/votes.csv) has one row per question. It contains the binary answerability label, the match count for the always-abstain baseline, each strategy’s response indicator, the four match counts and the four mean model times in milliseconds. Rows are sorted by these numbers. There are no question IDs, image paths, images, participant text or predictions.

The replay reconstructs the reported metrics from these numbers. Rechecking normalization or rerunning inference requires the source annotations or models.

## Run new experiments

Start from the repository root with the [Pi environment](../../docs/hardware.md) activated. Supply your own VizWiz validation data and compatible compiled models. Obtain access through [VizWiz](https://vizwiz.org/tasks-and-datasets/vqa/). The sampler expects converted `val-*.parquet` shards in `vision/data/raw/external/vizwiz_vqa/`.

| Required column | Representation |
| --- | --- |
| `question_id` | Stable unique ID |
| `question` | Question text |
| `category` | `unanswerable` or an answerable category |
| `answers` | List of ten original answer strings |
| `image` | Struct with encoded `bytes` and image `path` |

The sampler needs OCR assets. B needs YOLO, C needs both OCR models, and D needs a SigLIP2 image encoder HEF plus a matching phrase bank and embedding matrix. The [backend defaults](pipeline/direct_qa_backend.py) use `benchmarks/vizwiz/models/` for the bank and vectors. The original bank is excluded. Exact replication of D requires the original assets.

```bash
python -m pip install -r requirements-benchmark.txt
python benchmarks/vizwiz/select_vizwiz_val_sample.py --sample-size 1000 --seed 20260309
python benchmarks/vizwiz/run_policy_repeats.py --runs 3 --warmup 5 --policies A B C D
python benchmarks/vizwiz/aggregate_policy_repeats.py --runs 3 --policies A B C D
python benchmarks/vizwiz/export_votes.py \
  benchmarks/vizwiz/runs/repeat_aggregate_all_rows.csv \
  benchmarks/vizwiz/runs/votes.csv
python benchmarks/vizwiz/replay.py benchmarks/vizwiz/runs/votes.csv
```

You can pass `--policies A B C` to both the runner and aggregator if D’s assets are unavailable. The compact export and replay require all four strategies with identical scored responses across repeats. Keep the full aggregate if your repeats vary.

Runs write per-question checkpoints to `benchmarks/vizwiz/runs/`. Resume an interrupted run with `vizwiz_official_bench.py --resume RUN_DIR` and the same policy, data directory, model and prompt settings. Use a fresh output directory for a new run. Checkpoints and summaries from earlier scoring versions are rejected.
