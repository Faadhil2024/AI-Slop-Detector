# Data card

## Wikipedia paired dataset

- Source: [gouwsxander/wikipedia-human-ai](https://huggingface.co/datasets/gouwsxander/wikipedia-human-ai).
- Pinned revision: `16d0413462f4527e01aa47ff853fbf5454cdadd1`.
- File: `wikipedia.jsonl`; upstream's published SHA-256: `1a3e3fe05c5ebe059ea749bc920dd90cfbfe27008afbf0345c2fbd63a69d4bfb`.
- The [reference repository](https://github.com/gouwsxander/slop-detector) identifies GPT-5 Nano as its generator and describes a summarize-and-rewrite process. We reuse the provided pairs without paid generation.
- The dataset card declares MIT. Wikipedia text is also subject to [Wikimedia content licensing and attribution terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use). Original article revision IDs are not provided by this paired dataset. We retain titles and article links and do not commit or redistribute the raw or normalized text.

### Normalization

Each valid pair becomes two examples with one binary label each (0 for the source's human label and 1 for its generated label). The source group's ID is derived from the canonical Wikipedia title; related paragraphs and rewrites can therefore be assigned together when splitting. Text is preserved exactly. A separate Unicode/case/whitespace-insensitive fingerprint is retained for later duplicate analysis. Identical-text pairs and repeated pair fingerprints are skipped and counted; malformed rows stop preparation instead of silently dropping data.

The manifest records checksums, pair and group counts, label counts, and the number of skipped examples. No train/validation/test partition is assigned at this stage. Cross-dataset duplicate linking and holdout assignment are separate components.

### Verified full-file preparation

| Check | Observed result |
| --- | ---: |
| Source rows scanned | 9,970 |
| Identical-text pairs excluded | 5 |
| Repeated pairs excluded | 0 |
| Accepted pairs | 9,965 |
| Human samples | 9,965 |
| Generated samples | 9,965 |
| Unique article groups | 5,162 |

[The aggregate validation manifest](reports/data/wikipedia_validation.json) records the verified input and output checksums. A second full run produced the same output checksum. Every sample ID is unique, each accepted pair contains one sample with each label and the same source group, and canonical titles map consistently to a single article group. These are preparation measurements, not classifier results.

### Limitations

The upstream human label is a provenance assumption, not verified authorship. Wikipedia edits may themselves contain generated content. The paired dataset covers one domain and generator family; results on it alone cannot establish out-of-distribution generalization. A `--limit` run is only a pipeline check, not a representative training sample.

## RAID subset

- Source: [RAID dataset card](https://huggingface.co/datasets/liamdugan/raid) and [official benchmark repository](https://github.com/liamdugan/raid). The card declares MIT; original source material in the benchmark has its own terms. We use the public labeled release for local research without redistributing its texts or claiming rights in underlying articles, reviews, recipes or abstracts.
- Input: [clean labeled training export](https://dataset.raid-bench.xyz/train_none.csv), approximately 802 MB according to the benchmark repository. The official hosted CSV does not expose an immutable revision/checksum in its README. The script records the actual SHA-256 of downloaded bytes; subsequent runs can require that exact hash.
- Domains: Wikipedia, scientific abstracts, movie reviews, book summaries and recipes. These are the planned domain partitions, not an official RAID leaderboard test.
- Selection: clean samples with random sampling decoding, no repetition penalty, and one human anchor plus one seeded candidate from each GPT, Mistral, MPT, LLaMA and Cohere family. All chosen samples stay linked through the documented human `source_id` field. The subset is intentionally not class-balanced at ingestion; the downstream training/evaluation protocol will control weighting and balance.
- Groups are ranked by seed and source ID rather than CSV order or text content. The run stops rather than silently underfilling a domain or accepting indistinguishable human/AI representatives. Raw and normalized files remain outside Git.

No official test labels are downloaded. No final train/validation/calibration/test assignment is made during normalization.

### Verified RAID preparation

The 20-group-per-domain smoke test produced 600 examples. The full 450-group-per-domain run produced 13,500 examples from 2,250 distinct human source groups after scanning 467,985 labeled clean records. Each group has one human example and exactly one selected generation per five family categories. Every sample ID is unique; all generated examples use clean sampling with no repetition penalty.

| Measurement | Observed value |
| --- | ---: |
| Selected source groups per domain | 450 |
| Records per domain | 2,700 |
| Human samples | 2,250 |
| Generated samples | 11,250 |
| Raw snapshot size (bytes) | 801,662,741 |

See the [aggregate RAID verification manifest](reports/data/raid_validation.json) for the observed snapshot hash, generator counts and output checksum. This is our locally constructed RAID research subset, not an official leaderboard score.

## Human writing evaluation

Learner-corpus source terms and measured counts will be recorded if suitable access is available. No learner-corpus material is claimed as acquired or used yet.

## Experimental partition audit

The joint [grouping report](reports/data/grouping_validation.json) and [split report](reports/data/split_validation.json) record the verified inputs, group construction and partition checksums. Grouping preceded splitting. Book summaries and recipes are held-out domains; LLaMA and Cohere are held-out generator families. Groups that contain held-out domains are reserved entirely for final testing. Held-out generator samples belonging to development groups are discarded rather than moved to test, preserving source-group isolation.

| Partition | Human | Generated | Total |
| --- | ---: | ---: | ---: |
| Train | 4,506 | 5,589 | 10,095 |
| Validation | 1,128 | 1,398 | 2,526 |
| Calibration | 1,146 | 1,418 | 2,564 |
| Threshold selection | 2,267 | 2,814 | 5,081 |
| Locked test | 3,151 | 7,836 | 10,987 |

These are the verified partition counts, not training-sample selection or model performance. Development experiments may only use train, validation, calibration and threshold partitions for their designated purposes. Final test scores must not determine thresholds or hyperparameters; human test records reused across generator panels must not be counted more than once in aggregate metrics. Exact duplicate and source-group overlap checks are exhaustive for the provided identifiers and fingerprints; near-duplicate linkage is approximate and cannot guarantee the absence of every semantic overlap.
