# AI Slop Detector

A research-oriented system for detecting model-generated English text under distribution shift. The project compares classical machine learning with parameter-efficient transformer fine-tuning and explores native, local inference in Rust.

**Status:** Wikipedia and RAID data preparation verified on their recorded source snapshots. No trained detector, benchmark scores or production-ready claims are available yet.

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
python -m unittest discover -s tests -v
```

The `train` profile executes a small PyTorch matrix multiplication and requires CUDA unless `--allow-cpu` is provided. `--json` provides machine-readable results; `--check-network` optionally probes GitHub, Hugging Face and PyPI. Storage minima are conservative development safeguards (1, 3, 15 and 8 GiB for the respective profiles), not measured requirements of the completed system. The checker exits nonzero when a required check fails.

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

## Reproducibility and responsible use

This is a research detector, not a tool for establishing authorship or proving academic misconduct. A model score reflects statistical similarity to training data and can be wrong, particularly on unfamiliar writing styles. Ambiguous predictions will support abstention.

Dataset acquisition will preserve upstream provenance, revisions and relevant attribution. Raw datasets, private samples, secrets and large model artifacts are excluded from Git. The repository will contain reproducible scripts, experiment configurations and aggregate reports; any released weights must have verified redistribution rights. The code license does not relicense third-party datasets or model weights.

## References

- [Reference Slop Detector project](https://github.com/gouwsxander/slop-detector) and [Wikipedia Human-AI dataset](https://huggingface.co/datasets/gouwsxander/wikipedia-human-ai).
- Dugan et al., **RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors**, ACL 2024. [Paper](https://arxiv.org/abs/2405.07940), [dataset](https://huggingface.co/datasets/liamdugan/raid).
- [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased).

The implementation is independent of the reference tutorial. Measured results and runnable setup instructions will be added as each component is validated.
