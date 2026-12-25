# AI Slop Detector

A research-oriented system for detecting model-generated English text under distribution shift. The project compares classical machine learning with parameter-efficient transformer fine-tuning and explores native, local inference in Rust.

**Status:** Dataset preparation, grouped experimental splits, shared input-window audit and matched training cohorts verified. No trained detector, benchmark scores or production-ready claims are available yet.

## Research question

How well do lightweight text detectors generalize to unseen generator families and writing domains while limiting false positives on human writing?

## Planned experiments

The primary comparison evaluates TF-IDF with logistic regression and DistilBERT with LoRA on identical locked test groups. A Wikipedia-only training condition and a mixed Wikipedia/RAID condition isolate the effects of architecture and training diversity. Related human and generated samples will remain together when partitioning.

- In-distribution, unseen-generator, unseen-domain and combined-shift evaluation.
- Accuracy, precision, recall, F1, AUROC, false-positive rate and detection at a calibration-selected 1% FPR threshold.
- Confidence calibration, selective prediction, coverage and error analysis on human writing, including non-native English where an appropriately licensed corpus is available.
- Latency, throughput, GPU memory and prediction agreement for comparable Python and Rust inference runs.

## Architecture

| Component | Planned implementation |
| --- | --- |
| Data preparation and evaluation | Python, versioned manifests and deterministic splits |
| Classical baseline | scikit-learn TF-IDF and logistic regression |
| Transformer training | PyTorch, DistilBERT and PEFT/LoRA |
| Model export | ONNX, exported once from trained weights |
| Local inference | Rust tokenizer, batched execution, calibration and CLI |
| Benchmarking | Shared input windows, model export, hardware and measurement protocol |

The Rust runtime will execute inference locally rather than call a Python API. Performance improvements will be measured, not assumed.

## Development preflight

The environment checker uses only the Python standard library and does not install packages or modify another project. Run it from the repository root:

```shell
python scripts/check_environment.py --profile bootstrap
python scripts/check_environment.py --profile data
python scripts/check_environment.py --profile train
python scripts/check_environment.py --profile rust
```

The `train` profile executes a small PyTorch matrix multiplication and requires CUDA unless `--allow-cpu` is provided. `--json` provides machine-readable results; `--check-network` optionally probes GitHub, Hugging Face and PyPI. Storage minima are conservative development safeguards (1, 3, 15 and 8 GiB for the respective profiles), not measured requirements of the completed system. The checker exits nonzero when a required check fails. Run the full test suite from the baseline environment below, which includes the tokenizer dependency.

## Wikipedia data preparation

This component requires only Python's standard library. The source URL, revision and expected SHA-256 are pinned. Start with a two-hundred-pair smoke test:

```shell
python -m scripts.prepare_wikipedia --download --limit 200
```

Once the smoke test passes, omit `--limit` to prepare the full pinned file. The pipeline writes the normalized examples and a checksum/count manifest beneath the Git-ignored `data/processed/` directory. See [DATA_CARD.md](DATA_CARD.md) for provenance and limitations. This component does not yet assign the experimental splits.

The RAID component also uses only the standard library and scans the official clean CSV sequentially instead of holding the complete benchmark in memory. The initial smoke test samples 20 complete source groups per domain:

```shell
python -m scripts.prepare_raid --download --groups-per-domain 20
```

This downloads approximately 802 MB (the clean labeled release, not the full adversarial dataset). Subsequent runs reuse that ignored raw file. The default 450 groups per domain is a proposed full-subset target, subject to verifying actual coverage and hardware limits. The manifest records the exact snapshot SHA-256; use `--expected-sha256` when reproducing a previously verified run.

## Leakage-safe document grouping

```shell
python -m scripts.group_documents
```

The grouping component verifies both normalized input manifests and builds a metadata-only index linking original source groups, shared canonical titles in the same domain, exact text fingerprints and likely near-duplicates. A connected component receives one stable leakage-group ID. Near-duplicate candidates use bottom-k word-shingle sketches and are confirmed by Jaccard similarity; this is approximate and does not prove that every possible semantic duplicate was found. Conflicting labels and repeated fingerprints are flagged for downstream handling. The later split engine must use these group IDs rather than split individual rows.

The [verified grouping report](reports/data/grouping_validation.json) covers all 33,430 prepared records. It reduces 7,412 original source groups to 7,396 connected leakage groups: 15 exact-duplicate links and one confirmed near-duplicate link. No exact fingerprint or original source group crosses the resulting components. This is a grouping audit, not yet a train/test split audit.

## Locked experimental splits

```shell
python -m scripts.split_documents
```

The versioned [split configuration](configs/split.json) allocates seen-domain leakage groups 40% train, 10% validation, 10% calibration, 20% threshold selection and 20% test, stratified by domain and source-dataset membership. Groups containing book summaries or recipes are assigned entirely to final test. LLaMA and Cohere generations are excluded from all development partitions, including calibration and threshold selection. They are retained only within the locked test groups. Exact duplicate samples are retained once, and label-conflicting text is excluded after grouping.

Threshold selection requires at least 1,000 independent human leakage groups. The component refuses to publish splits if groups or exact fingerprints cross partitions, development data contains holdout material, or any final test panel is empty. All output records and split indexes remain ignored under `data/splits/`; only aggregate reports are committed.

The [verified split report](reports/data/split_validation.json) records **31,253 included samples** after removing 2,160 held-out generator variants from development groups and 17 exact duplicate samples. The locked test contains 10,987 samples; the threshold-selection partition contains 1,299 independent human leakage groups. All three crossing checks are zero. Repeating the split produced an identical manifest, including all output checksums.

## Matched training conditions

```shell
python -m scripts.select_training
```

The [cohort configuration](configs/training_cohorts.json) selects two 4,000-sample, class-balanced candidate training sets from the verified training partition alone. Wikipedia-only uses 2,000 complete human/generated pairs. Mixed reuses 1,500 of those pairs and replaces the other 500 with one human/example-generation pair per RAID source group. RAID pairs are allocated across abstracts, reviews and Wikipedia, with GPT, Mistral and MPT generation counts balanced within each domain. This controls sample count and class balance while changing training diversity jointly across sources, domains and generators; it is not an isolated causal estimate of each factor. Multiple pairs from the same Wikipedia article may be selected, but remain within the same locked partition.

Only sample-ID pair indexes and a manifest are written under `data/cohorts/`. The [verified candidate cohort report](reports/data/training_cohorts_validation.json) records the counts and pair-index checksums; repeated selection produced the same manifest. These are full-text candidates, not yet model-ready: both architectures will use the same clipped text windows, and any newly identical windows must be audited before freezing the final cohorts. Evaluation samples are not read by the selection component.

## Shared model input windows

Install the baseline dependencies in an isolated project environment. On Windows PowerShell, the following also reuses compatible numerical packages from an existing system Python installation:

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir --only-binary=:all: -r requirements-baseline.txt
New-Item -ItemType Directory -Force data\tokenizer | Out-Null
curl.exe --fail --location --output data\tokenizer\tokenizer.json "https://huggingface.co/distilbert/distilbert-base-uncased/resolve/12040accade4e8a0f71eabdb258fecc2e7e948be/tokenizer.json"
.\.venv\Scripts\python.exe -m scripts.prepare_windows
.\.venv\Scripts\python.exe -m scripts.select_training --split-dir data/windows --output-dir data/cohorts/windowed
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The [window configuration](configs/input_window.json) pins the Apache-2.0 DistilBERT tokenizer revision and file checksum. The 128-token budget includes `[CLS]` and `[SEP]`. Prefix clipping preserves the original characters for TF-IDF (rather than decoding normalized subwords), avoids cutting words in the middle where possible, and verifies the resulting WordPiece IDs for the transformer. The clipped text and matching input IDs are stored locally, not committed.

Truncation can make previously distinct documents identical. The window audit detects collisions under both canonical text fingerprints and exact token sequences. It protects test, threshold, calibration and validation in that order, excluding colliding lower-priority rows without using their labels. It does not move documents between partitions or train on test data. Same-partition duplicates remain and are counted; a shared token sequence can legitimately have different labels. The original full-text split files are unchanged. Training must use the audited windows and reselected, matched cohorts, not the preliminary full-text indexes.

The [window audit report](reports/data/window_validation.json) verifies 31,252 usable windows, zero cross-partition collisions under either representation and 10,987 unchanged test memberships. One training row yielded no content tokens and was excluded. The [final training cohort report](reports/data/windowed_training_cohorts_validation.json) confirms 4,000 balanced examples per condition, with 1,000 RAID examples in mixed training. Both manifests reproduced identically. The first-128-token limit truncates 15,737 usable examples (7,715 of 10,987 test examples), so results will describe short-prefix detection rather than unrestricted full-document classification.

## Reproducibility and responsible use

This is a research detector, not a tool for establishing authorship or proving academic misconduct. A model score reflects statistical similarity to training data and can be wrong, particularly on unfamiliar writing styles. Ambiguous predictions will support abstention.

Dataset acquisition will preserve upstream provenance, revisions and relevant attribution. Raw datasets, private samples, secrets and large model artifacts are excluded from Git. The repository will contain reproducible scripts, experiment configurations and aggregate reports; any released weights must have verified redistribution rights. The code license does not relicense third-party datasets or model weights.

## References

- [Reference Slop Detector project](https://github.com/gouwsxander/slop-detector) and [Wikipedia Human-AI dataset](https://huggingface.co/datasets/gouwsxander/wikipedia-human-ai).
- Dugan et al., **RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors**, ACL 2024. [Paper](https://arxiv.org/abs/2405.07940), [dataset](https://huggingface.co/datasets/liamdugan/raid).
- [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased).

The implementation is independent of the reference tutorial. Measured results and runnable setup instructions will be added as each component is validated.
