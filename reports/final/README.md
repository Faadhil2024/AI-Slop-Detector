# Locked final evaluation — Version 1

The four fixed models evaluated 10,987 identical 128-token windows (3,151 human, 7,836 generated) across 2,199 leakage groups. No model, calibrator or cutoff was changed after opening the final test. The corresponding full aggregate reports are [E1](E1_test.json), [E2](E2_test.json), [E3](E3_test.json) and [E4](E4_test.json). Prediction-file checksums and all recorded metrics, including the grouped confidence intervals, were independently checked or reproduced from the saved predictions.

## Main comparison

E1/E3 are TF-IDF logistic regression; E2/E4 are DistilBERT with LoRA. E1/E2 use Wikipedia-only training, E3/E4 use mixed Wikipedia/RAID training. Calibrated operating-point metrics at 0.5:

| Metric | E1 | E2 | E3 | E4 |
| --- | ---: | ---: | ---: | ---: |
| AUROC (margin) | 0.6429 | 0.6084 | 0.7095 | 0.7187 |
| Grouped 95% AUROC interval | 0.6315–0.6537 | 0.5972–0.6204 | 0.6990–0.7209 | 0.7077–0.7300 |
| Accuracy | 52.33% | 55.87% | 62.12% | 64.28% |
| Precision | 83.99% | 84.11% | 86.25% | 86.79% |
| Recall | 40.96% | 47.00% | 55.78% | 58.87% |
| F1 | 55.07% | 60.30% | 67.75% | 70.15% |
| Human FPR | 19.42% | 22.09% | 22.12% | 22.28% |
| Brier score | 0.2986 | 0.3338 | 0.2617 | 0.2737 |
| ECE | 0.2834 | 0.3030 | 0.2308 | 0.2205 |

The test distribution is intentionally imbalanced (71.32% generated), so always predicting generated would have 71.32% accuracy but 100% human FPR and no meaningful ranking. Accuracy, F1 and precision alone can mislead. The positive-class prevalence here also means precision should not be interpreted as the probability of correct detection in real-world writing.

## Frozen low-FPR operating point

The decision cutoff was selected on a separate development partition targeting 1% human-window false positives. Test performance is *realized* performance at that already frozen cutoff, not a test-tuned recall at exactly 1% FPR.

| Metric | E1 | E2 | E3 | E4 |
| --- | ---: | ---: | ---: | ---: |
| AI detection rate | 13.26% | 15.82% | 21.01% | 24.66% |
| Grouped 95% recall interval | 12.19–14.32% | 14.79–16.75% | 19.87–22.16% | 23.41–25.88% |
| Human FPR | 0.70% | 0.60% | 1.30% | 1.21% |
| Grouped 95% FPR interval | 0.44–0.98% | 0.35–0.89% | 0.92–1.71% | 0.85–1.67% |
| Human false positives (of 3,151) | 22 | 19 | 41 | 38 |
| Correct AI flags (of 7,836) | 1,039 | 1,240 | 1,646 | 1,932 |
| Precision | 97.93% | 98.49% | 97.57% | 98.07% |
| F1 | 23.36% | 27.27% | 34.57% | 39.40% |

Both mixed-training models exceed the 1% human-window FPR target on the pooled test. E4's human-group any-FP rate is 1.73% (38 of 2,199 groups). The confidence intervals describe group-resampling uncertainty given the fixed models and cutoffs, not new training seeds or unknown distributions.

## Distribution shift

AUROC by comparison panel (humans from the corresponding domain status; human windows reused across generator-status panels):

| Panel | E1 | E2 | E3 | E4 |
| --- | ---: | ---: | ---: | ---: |
| Seen domain, seen generator | 0.8500 | 0.8535 | 0.8785 | 0.8961 |
| Seen domain, unseen generator | 0.7058 | 0.6693 | 0.8583 | 0.8675 |
| Unseen domain, seen generator | 0.5312 | 0.5612 | 0.5624 | 0.6210 |
| Unseen domain, unseen generator | 0.6182 | 0.6033 | 0.6185 | 0.6917 |

Recall at the frozen low-FPR cutoff:

| Panel | E1 | E2 | E3 | E4 |
| --- | ---: | ---: | ---: | ---: |
| Seen domain, seen generator | 35.62% | 37.45% | 40.81% | 35.48% |
| Seen domain, unseen generator | 6.30% | 6.30% | 27.59% | 20.00% |
| Unseen domain, seen generator | 0.26% | 4.44% | 8.41% | 19.00% |
| Unseen domain, unseen generator | 0.11% | 2.17% | 7.17% | 17.72% |

E4's AUROC remains highest across all four panels, but seen-domain generator transfer is easier than unseen-domain transfer here. E4 realizes 0.62% human FPR in seen domains versus 2.67% in unseen domains. The pooled result counts each human only once; it is not an average of the panel metrics.

### Writing domains

| Domain | E1 AUROC | E2 AUROC | E3 AUROC | E4 AUROC | E4 frozen recall | E4 human FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Abstracts | 0.5352 | 0.6777 | 0.7327 | 0.7829 | 24.67% | 0.00% |
| Books | 0.5943 | 0.6775 | 0.6903 | 0.7654 | 36.98% | 5.33% |
| Recipes | 0.5350 | 0.5582 | 0.5636 | 0.7877 | 0.00% | 0.00% |
| Reviews | 0.7820 | 0.8118 | 0.8849 | 0.8889 | 32.44% | 1.11% |
| Wikipedia | 0.8951 | 0.9228 | 0.8966 | 0.9205 | 34.61% | 0.63% |

The recipe result illustrates a failure of threshold transfer despite decent ranking: all 2,250 generated recipe windows were missed at E4's frozen cutoff. On books, 24 of 450 human windows were incorrectly flagged. Abstract and review human sample counts are only 90 each; zero observed false positives does not mean the true rate is zero.

### Generator families

Generated-window recall at the fixed cutoff; human FPR is undefined for positive-only generator subsets. Full reports also break down individual generators and domains.

| Family | E1 | E2 | E3 | E4 |
| --- | ---: | ---: | ---: | ---: |
| Cohere (unseen) | 1.11% | 2.91% | 9.23% | 14.62% |
| GPT (seen) | 30.67% | 34.25% | 34.70% | 34.95% |
| LLaMA (unseen) | 1.97% | 3.33% | 14.53% | 21.88% |
| Mistral (seen in mixed training) | 1.11% | 2.65% | 11.03% | 16.75% |
| MPT (seen in mixed training) | 1.88% | 4.70% | 12.31% | 17.61% |

Panel terminology is defined relative to the mixed training exposure; for the Wikipedia-only models, Mistral and MPT were also absent from training. The family-level results help make that distinction explicit.

## Calibration and abstention under shift

| Metric | E1 | E2 | E3 | E4 |
| --- | ---: | ---: | ---: | ---: |
| Raw ECE | 0.3221 | 0.3605 | 0.2412 | 0.2211 |
| Calibrated ECE | 0.2834 | 0.3030 | 0.2308 | 0.2205 |
| Raw Brier | 0.3068 | 0.3963 | 0.2425 | 0.2661 |
| Calibrated Brier | 0.2986 | 0.3338 | 0.2617 | 0.2737 |
| Selective coverage | 10.51% | 12.11% | 20.50% | 29.01% |
| Selective accuracy, covered only | 92.99% | 94.67% | 86.55% | 80.39% |
| AI falsely called human (all AI) | 0.75% | 0.66% | 3.34% | 7.49% |

Calibration helped on the dedicated threshold partition, but under test shift the Brier score worsened for E3 and E4, while ECE remained substantial. E4 abstained on 7,800 of 10,987 windows (70.99%), and its conditional accuracy was 80.39% on the remaining 3,187. Its false-human rate exceeded the development 1% target. Neither confidence nor abstention makes the detector reliable for academic misconduct or authorship judgments.

## CPU resource use

| Metric | E1 | E2 | E3 | E4 |
| --- | ---: | ---: | ---: | ---: |
| Scoring time (seconds) | 10.17 | 897.24 | 10.23 | 1,097.54 |
| Scored windows/second | 1,080.48 | 12.25 | 1,073.83 | 10.01 |
| Peak Python working set (MiB) | 486.93 | 770.59 | 491.00 | 718.70 |

Timings measure scoring on precomputed input windows; baseline feature extraction is included, transformer tokenization is not. They are not directly comparable end-to-end deployment measurements. Peak process working set includes imports and data loading. No GPU memory was measured for these CPU runs. The native inference benchmark will compare equivalent exported weights, inputs, and runtimes separately.

## Interpretation and limitations

- Training diversity improved the pooled ranking and frozen-cutoff recall within each architecture, but the primary protocol changes source, generator and domain diversity jointly. It cannot isolate the causal impact of each factor.
- E4 is the preselected transformer deployment candidate and observed leader on pooled AUROC and conservative detection; E3 is a competitive, much cheaper classical comparator. Their pooled AUROC intervals overlap, and no paired superiority test or multi-seed study was preregistered.
- The observed generalization gap is large (E4 validation AUROC 0.8990 versus final 0.7187). A short 128-token prefix, limited sample count, one seed, clean generations only, and approximate near-duplicate filtering constrain interpretation.
- No verified writer language-background labels are available in the locked dataset. A separate human-only learner-corpus evaluation would be needed for a claim about false positives on non-native English. Access, terms and provenance must be verified before use; do not infer language background from style.
- All models and operating points remain frozen. Scaling training data, context, architecture or calibration should be investigated in a new version with an independent evaluation protocol, rather than tuning on this test.
