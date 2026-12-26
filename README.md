# AI Slop Detector

A research-oriented system for detecting model-generated English text under distribution shift. The project compares classical machine learning with parameter-efficient transformer fine-tuning and explores native, local inference in Rust.

**Status:** Dataset preparation, leakage audit, all four training experiments, calibration, operating-point selection, locked final evaluation and E4 ONNX export are complete and verified. Native Rust inference and comparable deployment benchmarks are pending. This is a research detector, not a production-ready authorship classifier.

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

The `train` profile executes a small PyTorch matrix multiplication and requires CUDA unless `--allow-cpu` is provided. `--json` provides machine-readable results; `--check-network` optionally probes GitHub, Hugging Face and PyPI. Storage minima (1, 3, 5 and 8 GiB for the respective profiles) are development safeguards, not measured requirements of the completed system. The 5 GiB training gate assumes PyTorch is already provisioned; use a separate capacity check before a fresh multi-gigabyte CUDA wheel installation. The checker exits nonzero when a required check fails. Run the full test suite from the transformer environment below to include the LoRA integration tests.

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

## Classical baseline training

```powershell
.\.venv\Scripts\python.exe -m scripts.train_baseline --condition mixed --smoke-pairs 32
.\.venv\Scripts\python.exe -m scripts.train_baseline --condition wiki_only
.\.venv\Scripts\python.exe -m scripts.train_baseline --condition mixed
```

The [baseline configuration](configs/baseline.json) is fixed across E1 (Wikipedia-only) and E3 (mixed). It combines case-normalized word unigrams/bigrams and case-sensitive character 3–5-grams using sublinear TF-IDF, with sparse float32 features and a total vocabulary cap of 55,000. An L2-regularized logistic regression uses a single CPU thread, with no class weights because the selected training sets are balanced. Both vocabularies and IDF weights are fitted solely on each training cohort. The trainer checks the window and cohort checksums and verifies that no related groups or representations cross into validation.

The smoke command uses a small seeded, balanced subset and saves separate outputs; it is only a readiness check. Each full run scores the same complete validation partition at a fixed probability threshold of 0.5. The raw probabilities are not calibrated yet; the reported Brier score and equal-width-bin ECE describe their initial behavior. No calibration, threshold-selection or test files are opened. Inference at 1% FPR and abstention will be measured separately after calibration and threshold selection.

Saved scikit-learn pipelines, validation scores and detailed local reports are written under `artifacts/baseline/` (ignored by Git). The trainer checks that saving and reloading the model reproduces its scores to numerical tolerance. Only load joblib files that you created or otherwise trust; they are executable serialization formats. Timing and process peak working set are preliminary CPU measurements, not yet the controlled Python/Rust inference benchmark.

### Measured validation results

Both models fit 4,000 examples and scored the identical 2,526-example validation split. These are uncalibrated scores at the default 0.5 decision threshold (not the locked final test).

| Metric | E1: Wikipedia-only | E3: mixed |
| --- | ---: | ---: |
| Accuracy | 78.38% | 80.13% |
| Precision (generated) | 86.22% | 85.16% |
| Recall (generated) | 72.53% | 77.61% |
| F1 | 0.7879 | 0.8121 |
| AUROC | 0.8531 | 0.8792 |
| Human false-positive rate | 14.36% | 16.76% |
| Brier score | 0.1630 | 0.1531 |
| ECE (10 equal-width bins) | 0.1000 | 0.1067 |
| CPU fit time (single run) | 7.98 s | 8.35 s |
| Process peak working set | 371.4 MiB | 393.8 MiB |

Mixed training improved validation AUROC for abstracts (0.5358 to 0.7081) and reviews (0.6775 to 0.8278), while Wikipedia AUROC was nearly unchanged (0.9088 to 0.9070). These observations suggest that training diversity can help on some domains, but the unseen-domain and unseen-generator test is still required. The default threshold also produces many false positives, and the mixed model's false-positive rate and ECE are higher. Neither result supports reliable authorship judgments.

The aggregate [E1 report](reports/baseline/E1_validation.json) and [E3 report](reports/baseline/E3_validation.json) contain per-domain metrics, per-generator recall, probability reliability bins, lineage and artifact checksums. Independent retraining produced identical model files and validation prediction hashes on this laptop, as recorded in the [reproducibility report](reports/baseline/reproducibility.json). To repeat without overwriting the primary artifacts, append `--output-dir artifacts/baseline/repeat` to each full training command and compare the `model_sha256` and `validation_predictions_sha256` fields. Timing is not expected to reproduce exactly.

## Memory-aware transformer batching

The initial [batching configuration](configs/transformer_batches.json) uses four training examples per micro-batch and eight micro-batches per optimizer step (effective batch size 32). Precomputed WordPiece IDs are padded to a multiple of eight within each batch, never beyond 128 tokens. A fixed-seed shuffled length-bucket schedule reduces padding without dropping examples or using labels to form buckets. Validation preserves the original sample order. Gradient accumulation weights each mean micro-batch loss by its share of the total examples in the optimizer step, including a potentially shorter final batch.

Run the audit from an environment with PyTorch installed; no Transformers package or model weights are needed:

```powershell
python -m scripts.check_transformer_batches --device cpu
# From an existing CUDA-enabled Python environment:
python -m scripts.check_transformer_batches --device cuda
```

The audit reads the same verified train/validation windows as the baseline, checks that each sample's IDs and masks survive collation, and optionally transfers a real batch to CUDA and performs a small synthetic FP16 matrix-product backward pass. The full unit test suite now also requires PyTorch (CPU is sufficient).

| One training epoch | Wikipedia-only | Mixed |
| --- | ---: | ---: |
| Training samples | 4,000 | 4,000 |
| Micro-batches | 1,000 | 1,000 |
| Planned optimizer steps | 125 | 125 |
| Unbucketed allocated token slots | 490,240 | 503,904 |
| Bucketed allocated token slots | 378,848 | 412,896 |
| Reduction in allocated token slots | 22.72% | 18.06% |

The [batch audit](reports/transformer/batch_audit.json) verifies exact CPU/GPU batch agreement and finite, nonzero FP16 gradients on an RTX 2050 with PyTorch 2.6.0+cu124. These are data-batching and synthetic CUDA probe results, not DistilBERT training or inference performance. Full fine-tuning can use explicit CPU fallback if a CUDA-enabled environment is unavailable.

## LoRA architecture smoke test

Use a separate environment so transformer dependency versions do not change the baseline environment. On Windows with an existing compatible CPU or CUDA PyTorch installation, system-site packages can be reused:

```powershell
python -m venv --system-site-packages .venv-transformer
.\.venv-transformer\Scripts\python.exe -m pip install --no-cache-dir --only-binary=:all: -r requirements-transformer.txt
.\.venv-transformer\Scripts\python.exe -m scripts.check_environment --profile train --allow-cpu
.\.venv-transformer\Scripts\python.exe -m unittest discover -s tests -v
.\.venv-transformer\Scripts\python.exe -m scripts.check_lora --device cpu
```

The requirements pin the Transformers, PEFT, Accelerate and safetensors stack separately from PyTorch. Before a fresh CUDA PyTorch installation, check both the compressed wheel size and available space for extraction; use the official PyTorch wheel index and avoid caching an extra copy. A GPU training run must pass the `train` profile without `--allow-cpu` unless explicitly configured for CPU fallback.

The [LoRA configuration](configs/lora.json) applies rank-8 adapters to the DistilBERT query/value projections, with scaling alpha 16 and dropout 0.05. The pretrained encoder will be frozen while both classification head layers (`pre_classifier` and `classifier`) remain trainable and are included in adapter saves. The smoke component initializes a deliberately tiny random DistilBERT, takes exactly one optimizer step using audited training inputs, verifies that frozen parameters did not change, saves only a safetensors adapter and reloads it into the identical seeded base. No real pretrained checkpoint is downloaded by this check.

The [smoke report](reports/transformer/lora_smoke.json) records 32 examples in one optimizer step, 3,170 trainable parameters in the tiny test architecture and a 14,200-byte adapter. Reloaded logits agreed exactly. These numbers validate the LoRA setup and serialization, not the parameter count or model quality of the future full-size detector.

## Pretrained DistilBERT experiments

Download the two required files from the same pinned revision used by the tokenizer. They remain local under the Git-ignored `artifacts/` directory, with both SHA-256 checksums verified by the loader. Resumable transfers avoid fetching other checkpoint formats or duplicating weights in a model cache.

```powershell
New-Item -ItemType Directory -Force artifacts\distilbert-base | Out-Null
$base = 'https://huggingface.co/distilbert/distilbert-base-uncased/resolve/12040accade4e8a0f71eabdb258fecc2e7e948be'
curl.exe -fL --retry 5 --retry-delay 5 -C - -o artifacts\distilbert-base\config.json "$base/config.json"
curl.exe -fL --retry 5 --retry-delay 5 -C - -o artifacts\distilbert-base\model.safetensors "$base/model.safetensors"
.\.venv-transformer\Scripts\python.exe -m scripts.train_distilbert --condition mixed --device cpu --smoke-pairs 2
```

The [training configuration](configs/transformer_training.json) specifies the pinned checkpoint, three full-run epochs, a linear learning-rate schedule with 10% warmup, and predefined best-epoch selection by validation AUROC (earliest epoch wins ties). The loader requires all encoder parameters to load and accepts newly initialized binary classification layers and discarded masked-language-model heads only. Training uses the matched cohorts, AdamW on only trainable LoRA/head parameters, exact sample-weighted gradient accumulation, and FP16 autocast with a gradient scaler on CUDA. CPU fallback uses FP32. Validation uses ordered, FP32 logits for consistent probability diagnostics.

Once the smoke test passes and the selected runtime is ready, the two full conditions can be run independently:

```powershell
.\.venv-transformer\Scripts\python.exe -m scripts.train_distilbert --condition wiki_only --device cuda
.\.venv-transformer\Scripts\python.exe -m scripts.train_distilbert --condition mixed --device cuda
```

Use `--device cpu` explicitly if CUDA is unavailable; full CPU training may take considerably longer. Smoke results are not comparable to the full baseline results. The best checkpoint contains just the adapter and classification layers, plus local validation predictions and an aggregate report. The trainer reloads the adapter into the same base and verifies a validation-batch logit round trip. Outputs are stored below `artifacts/transformer/runs/`; an existing run directory is never silently overwritten. Specify a new `--output-dir` to repeat a run. Calibration, threshold-selection and final test records are not opened.

The [pretrained smoke report](reports/transformer/pretrained_smoke.json) verifies loading the official 267,954,768-byte checkpoint, one CPU optimizer step on four real training examples, and exact adapter reload agreement on four validation examples. The full-size wrapped model has 67,694,596 parameters, of which 739,586 (1.09%) are trainable, including both classification head layers. The serialized adapter is 2,962,192 bytes. The report intentionally omits accuracy and other quality scores for this extremely small smoke sample.

### Completed transformer experiments (measured validation results)

Both LoRA runs used the same model and training configuration. Each completed three epochs (375 optimizer steps) with 4,000 matched-cohort training samples. Checkpoint selection used validation AUROC only; epoch 3 was selected for both. All four models scored the exact same 2,526 ordered validation samples. The CPU training and validation loop timings below exclude setup and artifact serialization.

| Transformer run | E2: Wikipedia-only | E4: Mixed |
| --- | ---: | ---: |
| Validation AUROC, epoch 1 | 0.8371 | 0.8637 |
| Validation AUROC, epoch 2 | 0.8580 | 0.8892 |
| Validation AUROC, epoch 3 | 0.8588 | 0.8990 |
| Training duration | 33.83 min | 36.90 min |
| Validation duration | 11.65 min | 12.19 min |
| Peak Python process working set | 958.59 MiB | 908.57 MiB |
| Adapter size | 2,962,192 bytes | 2,962,192 bytes |
| Reload max logit delta | 0 | 0 |

Full aggregate reports: [E2](reports/transformer/E2_validation.json) and [E4](reports/transformer/E4_validation.json). Adapter/prediction checksums, training-cohort lineage, exact validation ID/label agreement and independently recomputed aggregate metrics were verified before recording each report. GPU training memory is not applicable to the CPU runs.

### Four-way validation comparison

| Metric (uncalibrated, threshold 0.5) | E1: TF-IDF Wiki | E2: DistilBERT Wiki | E3: TF-IDF Mixed | E4: DistilBERT Mixed |
| --- | ---: | ---: | ---: | ---: |
| Accuracy | 78.38% | 80.56% | 80.13% | 81.12% |
| Precision | 86.22% | 82.37% | 85.16% | 79.92% |
| Recall | 72.53% | 82.55% | 77.61% | 87.98% |
| F1 | 78.79% | 82.46% | 81.21% | 83.76% |
| AUROC | 0.8531 | 0.8588 | 0.8792 | 0.8990 |
| Human false-positive rate | 14.36% | 21.90% | 16.76% | 27.39% |
| Brier score | 0.1630 | 0.1563 | 0.1531 | 0.1359 |
| ECE | 0.1000 | 0.1115 | 0.1067 | 0.0712 |

| Validation AUROC by domain | E1 | E2 | E3 | E4 |
| --- | ---: | ---: | ---: | ---: |
| Abstracts | 0.5358 | 0.6066 | 0.7081 | 0.7021 |
| Reviews | 0.6775 | 0.7753 | 0.8278 | 0.8512 |
| Wikipedia | 0.9088 | 0.9274 | 0.9070 | 0.9256 |

E4 achieves the highest aggregate AUROC and F1, and lowest Brier score and ECE on validation. Compared with E2, mixed training improves AUROC by approximately 0.0402. The gains are not uniform across domains: E3 slightly exceeds E4 on abstracts. At the default threshold, E4 incorrectly labels 309 of 1,128 human validation samples (E2: 247), despite its higher recall. Higher AUROC does not imply a low false-positive rate at an arbitrary threshold; separate calibration and threshold-selection partitions are required. These are descriptive validation comparisons from one seed, not final held-out results or proof of statistically significant improvements.

The four trained candidates remain fixed for comparative calibration and locked evaluation. Larger training sets, longer contexts and additional architectures are potential follow-up experiments, not changes to this primary protocol.

## Frozen-model development scoring

Before fitting a calibrator or selecting a threshold, score both dedicated development partitions with each saved model. This uses the existing environments and checkpoints; no training or network access is required.

```powershell
# Readiness check: 16 windows per development partition, per model.
foreach ($experiment in @('E1', 'E3', 'E2', 'E4')) {
    .\.venv-transformer\Scripts\python.exe -m scripts.score_development --experiment $experiment --smoke-records 16
    if ($LASTEXITCODE -ne 0) { break }
}
# Full scoring, once the readiness check passes.
foreach ($experiment in @('E1', 'E3', 'E2', 'E4')) {
    .\.venv-transformer\Scripts\python.exe -m scripts.score_development --experiment $experiment
    if ($LASTEXITCODE -ne 0) { break }
}
```

The scorer verifies the recorded training report, artifact hashes, shared-window manifest and cohort checksums, and replays an ordered validation batch against saved predictions before generating new scores. The baseline margin is the logistic regression decision function; the transformer margin is the generated-class logit minus the human-class logit. Applying the sigmoid to either margin gives the original generated-class probability. Retaining the unbounded margin avoids discarding information in probabilities rounded close to 0 or 1.

Full runs use all 2,564 calibration windows and 5,081 threshold-selection windows, in their original order. Only these partitions and the validation replay are allowed; the test file cannot be opened by this scorer. Each run writes checksummed score files and a report under `artifacts/development_scores/{smoke,full}/E*`. Prediction rows remain local and ignored. Existing output directories are not overwritten; use `--output-dir` for a separate repeat. Smoke scores are readiness checks, not calibration data or model-quality results.

The [verified scoring smoke report](reports/calibration/development_scoring_smoke.json) records 128 development scores across the four real saved models and 32 validation replay predictions. Both baselines reproduced their saved probabilities exactly; both adapters reproduced their original logit margins exactly, with probability differences below 1e-7 due to floating-point sigmoid/softmax calculations. All four targeted tests passed, including rejection of test-partition access, manifest changes and held-out development examples. Full scoring subsequently completed: all 30,580 predictions, input hashes, score hashes, ordered IDs and labels were verified. The four model-specific score reports are embedded in the frozen operating-point report below.

## Calibration and selective decisions

```powershell
.\.venv-transformer\Scripts\python.exe -m scripts.calibrate
.\.venv-transformer\Scripts\python.exe -m unittest discover -s tests -p 'test_calibrate.py' -v
```

[Calibration configuration](configs/calibration.json) and [frozen operating-point report](reports/calibration/operating_points.json). Each calibrator fits `sigmoid(slope * margin + intercept)` with a positive slope by minimizing binary negative log-likelihood over the 2,564 calibration windows only. A positive slope preserves the ranking before rounding; calibration cannot improve ranking by itself. Probability diagnostics on the separate 5,081 threshold-selection windows evaluate calibration transfer. The fitting-set diagnostics are also included, labeled separately.

The binary operating point uses the strict margin rule `margin > cutoff`. Sort the 2,267 human threshold margins and place the cutoff at the first disallowed score: at most `floor(0.01 * 2267) = 22` human windows can be flagged. Ties at the cutoff are not flagged. This is an empirical **window-level** target, not a guarantee on independent human groups or shifted test data. The threshold report also counts independent human groups with at least one false-positive window. No final test outcomes were used.

| Threshold-set metric | E1 | E2 | E3 | E4 |
| --- | ---: | ---: | ---: | ---: |
| Recall at selected 1% FPR target | 36.64% | 37.10% | 41.76% | 34.90% |
| Realized human-window FPR | 0.97% | 0.97% | 0.97% | 0.97% |
| Human-group any-FP rate | 1.69% | 1.62% | 1.69% | 1.62% |
| Raw ECE | 0.0835 | 0.1133 | 0.1007 | 0.0775 |
| Calibrated ECE | 0.0541 | 0.0919 | 0.0365 | 0.0344 |
| Raw Brier score | 0.1630 | 0.1600 | 0.1537 | 0.1426 |
| Calibrated Brier score | 0.1561 | 0.1532 | 0.1420 | 0.1326 |

E3 has the strongest detection rate at this specific low-FPR operating point; E4 had the strongest aggregate validation AUROC and has the lowest calibrated Brier score and ECE on the threshold partition. Overall AUROC and low-FPR recall capture different aspects of performance. E4 remains the planned transformer for the native inference engineering comparison, not a claim of best low-FPR detection.

For selective prediction, the upper cutoff is constrained by the same 1% human-window false-positive target; the lower cutoff is constrained by a separate 1% false-human target on generated windows (at most 28 of 2,814). Both bounds are additionally constrained to their respective sides of calibrated probability 0.5. Use the strict raw-margin cutoffs recorded in the report, not rounded display probabilities: predict human below the lower cutoff, generated above the upper cutoff, and uncertain in between (including equality). The reported probability is a calibrated development-distribution score, not a probability of actual authorship on arbitrary inputs.

| Selective threshold-set metric | E1 | E2 | E3 | E4 |
| --- | ---: | ---: | ---: | ---: |
| Coverage | 21.91% | 21.94% | 30.35% | 27.10% |
| Accuracy among non-abstained windows | 95.51% | 95.52% | 96.76% | 96.37% |
| Human false-generated errors | 22 | 22 | 22 | 22 |
| Generated false-human errors | 28 | 28 | 28 | 28 |

These high conditional accuracies apply to only 22–30% of the threshold windows; the rest abstain. They must not be presented as overall model accuracy. The cutoffs were selected on this partition, and their realized test errors and coverage can differ. All four calibrators and cutoffs are fixed for the final test, including the 1% target and abstention rules. The test partition has not been opened by this component.

All 81 unit/integration tests passed after this component. Independently recomputed decision counts and error budgets agreed, and repeating calibration with `--output artifacts/calibration/repeat/operating_points.json` reproduced the exact report SHA-256 `bd4bbcbf17656667edc9da89f82b58e90a9a38d13db85ed33ba37cfaa2142079` on the recorded environment.

## Locked final evaluation

Only run this step once the four trained artifacts, calibration coefficients and operating points are frozen. The `--confirm-final` flag explicitly authorizes opening the final test; the script otherwise exits before accessing it.

```powershell
foreach ($experiment in @('E1', 'E3', 'E2', 'E4')) {
    .\.venv-transformer\Scripts\python.exe -m scripts.evaluate_final --experiment $experiment --confirm-final
    if ($LASTEXITCODE -ne 0) { break }
}
```

Every experiment scores the same 10,987 test windows once, preserving their order and checking the original split audit, window checksum, held-out metadata, model identity and calibration report. It reports uncalibrated and calibrated metrics at probability 0.5, the **realized** FPR and recall using the already frozen low-FPR cutoff, and coverage, class-specific errors and accuracy on non-abstained windows. There is no fitting or threshold adjustment. The pooled result includes each window once; the four shift panels reuse human samples only when comparing seen and unseen generators within the same domain-status category. Per-domain reports include human false positives; generator and generator-family reports are positive-only (recall and abstention, not an undefined generator-specific FPR).

The [evaluation configuration](configs/final_evaluation.json) predefines 500 group-bootstrap resamples with seed 42 and 95% percentile intervals for pooled and shift-panel AUROC, calibrated F1, frozen FPR, frozen recall, selective coverage and conditional accuracy. Resampling whole leakage groups preserves related human and generated variants, rather than treating each window as independent. These intervals are conditional on the fixed models and operating points; they do not quantify retraining variability. No group-bootstrap or threshold-set estimate guarantees performance on new distributions. The dataset does not contain verified non-native-English writer labels, so language-background-specific false-positive claims cannot be made from this test.

The output under `artifacts/final_evaluation/E*` contains local predictions (IDs, true labels and scores only) and aggregate test reports, with checksums binding the predictions to the frozen protocol. An existing output directory is never overwritten. A separate rerun requires a new `--output-dir` and must not modify the protocol after viewing the primary results. The scoring time covers model inference on precomputed windows, not end-to-end tokenization or comparable Python/Rust deployment latency; those measurements are a separate component. GPU memory is not applicable to the explicit CPU evaluation.

The evaluator passed six targeted tests (including a synthetic end-to-end report, grouped-bootstrap reproducibility, panel membership and confirmation/identity guards) and the complete 87-test suite. A separate preflight verified all four real frozen artifact identities and the recorded source split audit without reading the test windows. These are implementation checks, not final evaluation results.

### Measured final results

All four models completed the locked CPU evaluation. [Detailed final analysis](reports/final/README.md) · [E1](reports/final/E1_test.json) · [E2](reports/final/E2_test.json) · [E3](reports/final/E3_test.json) · [E4](reports/final/E4_test.json).

| Final test metric | E1 | E2 | E3 | E4 |
| --- | ---: | ---: | ---: | ---: |
| AUROC | 0.6429 | 0.6084 | 0.7095 | 0.7187 |
| Calibrated F1 at 0.5 | 55.07% | 60.30% | 67.75% | 70.15% |
| Recall at frozen low-FPR cutoff | 13.26% | 15.82% | 21.01% | 24.66% |
| Realized human FPR at frozen cutoff | 0.70% | 0.60% | 1.30% | 1.21% |
| Selective coverage | 10.51% | 12.11% | 20.50% | 29.01% |
| Selective accuracy (covered only) | 92.99% | 94.67% | 86.55% | 80.39% |

Mixed-domain training improved pooled AUROC within both architectures. E4 had the highest pooled AUROC and frozen-cutoff recall, but its clustered 95% AUROC interval (0.7077–0.7300) overlaps E3 (0.6990–0.7209). Its CIs and performance do not justify claims of statistically established superiority or a universal 1% false-positive rate. In the combined-shift panel, E4 detected only 17.72% of generated windows and flagged 2.67% of human windows. On recipes specifically, the frozen cutoff detected none of 2,250 generated windows, even though AUROC was 0.7877. These findings show why ranking, calibrated scores and deployment thresholds must be evaluated separately. The frozen models and thresholds remain unchanged.

All 43,948 ordered prediction rows were checked against the same test membership, the saved model and frozen calibration identities, and the prediction checksums. Every pooled, panel, domain and generator metric and every group-bootstrap interval was reproduced from saved predictions; no model retraining was needed. Aggregate reports are committed; raw predictions and text remain local.

## Portable ONNX inference bundle

E4 was preselected for the transformer deployment comparison. Export merges the trained LoRA weights and the two saved classification layers into the pinned FP32 base encoder, checks the merged logits against the original adapter model, and exports one ONNX graph (opset 17) with dynamic batch and sequence dimensions. No training or quantization is performed. Inputs are `input_ids` and `attention_mask` (int64); output is `[batch, 2]` logits, ordered human then generated. Decisions use the unchanged calibrated sigmoid and strict raw-margin cutoffs from the frozen report.

```powershell
# If ONNX packages are missing, install only after checking available storage.
# .\.venv-transformer\Scripts\python.exe -m pip install --no-cache-dir --only-binary=:all: -r requirements-export.txt
.\.venv-transformer\Scripts\python.exe -m scripts.check_onnx_export
.\.venv-transformer\Scripts\python.exe -m scripts.export_onnx
```

The tiny smoke test uses nonzero synthetic LoRA updates, checks the dynamic graph with different sequence widths and batch sizes, and requires logit, probability and decision parity. It does not validate the real E4 checkpoint. By default the full exporter requires at least 2 GiB free disk and 3 GiB available RAM, a conservative local safeguard for the uncompressed graph and transient export allocations. It refuses to overwrite an existing output directory; close unused applications or free storage if the guard fails, and use `--output-dir` for a separate attempt if a previous export was interrupted. The default output is `artifacts/deployment/E4/`.

For a low-RAM Windows laptop, explicitly opt into `--allow-paging` only when willing to tolerate slower export and reduced system responsiveness. This keeps the original default guard intact and requires at least 6 GiB free disk, 1.5 GiB available physical RAM, and 4 GiB verified Windows commit headroom. It uses a read-only Windows performance query and does not change the page file, system settings or model. If the query fails or any resource limit is unmet, it refuses to export. These thresholds are conservative safeguards, not a guarantee that an export will succeed; the runtime report records whether the fallback was used.

```powershell
.\.venv-transformer\Scripts\python.exe -m scripts.export_onnx --allow-paging
```

All eight targeted export tests passed after adding this option. The actual Windows paging preflight passed with 6.80 GiB free disk, 1.90 GiB available RAM and 7.16 GiB commit headroom; this verified only the resource guard, not full-model export.

The [export configuration](configs/onnx_export.json) specifies ONNX Runtime CPU execution, four intra-op threads, one inter-op thread and graph optimization enabled. The real exporter verifies the frozen and evaluated model identity before accessing only validation and original synthetic inputs. It checks the merged model and ONNX Runtime logits, calibrated probabilities and exact decision agreement across short, long and mixed-width batches. The bundle contains the graph, the identical pinned tokenizer, portable model/threshold metadata and original synthetic parity cases for the later Rust runtime. A successful export report is required before native deployment benchmarks; no final test data is read or scored by this component.

The [verified tiny export report](reports/deployment/onnx_export_smoke.json) records a 135,154-byte ONNX graph, three dynamic input shapes (2×8, 1×4 and 1×12), a maximum absolute ONNX-vs-adapter logit difference of 3.73e-9 and exact decision agreement. All five original targeted export tests passed. ONNX 1.23.0 and ONNX Runtime 1.20.1 were already installed; no dependencies were added to the local environment. The initial full export was gated on available RAM.

### Measured E4 export results

The [full verified E4 export report](reports/deployment/E4_export.json) records a successful FP32 export using the guarded Windows paging mode, with 2.43 GiB available RAM, 7.17 GiB free disk and 6.96 GiB commit headroom at startup. The graph is 267,945,375 bytes (255.53 MiB); export itself took 2.88 seconds, excluding model loading, merging and verification. Peak whole-process working set was 1,560.04 MiB.

| Parity check (18 input rows across four batches) | Max absolute logit difference | Binary and selective decision agreement |
| --- | ---: | ---: |
| Original adapter vs merged PyTorch | 7.15e-7 | 18/18 |
| Original adapter vs ONNX Runtime | 6.68e-6 | 18/18 |

The maximum calibrated-probability difference between original adapter and ONNX Runtime was 2.01e-6. All bundle hashes and frozen identities were independently verified; a fresh ONNX session reproduced all eight synthetic fixture logits exactly, with the same token IDs, calibrated scores and decisions. These are numerical parity checks on the specified inputs, not proof of equivalence for every possible input, model accuracy measurements or a deployment speed benchmark. The actual graph and tokenizer remain local in `artifacts/deployment/E4/` for the later native inference comparison.

## Reproducibility and responsible use

This is a research detector, not a tool for establishing authorship or proving academic misconduct. A model score reflects statistical similarity to training data and can be wrong, particularly on unfamiliar writing styles. Ambiguous predictions will support abstention.

Dataset acquisition will preserve upstream provenance, revisions and relevant attribution. Raw datasets, private samples, secrets and large model artifacts are excluded from Git. The repository will contain reproducible scripts, experiment configurations and aggregate reports; any released weights must have verified redistribution rights. The code license does not relicense third-party datasets or model weights.

## References

- [Reference Slop Detector project](https://github.com/gouwsxander/slop-detector) and [Wikipedia Human-AI dataset](https://huggingface.co/datasets/gouwsxander/wikipedia-human-ai).
- Dugan et al., **RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors**, ACL 2024. [Paper](https://arxiv.org/abs/2405.07940), [dataset](https://huggingface.co/datasets/liamdugan/raid).
- [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased).

The implementation is independent of the reference tutorial. Measured results and runnable setup instructions will be added as each component is validated.
