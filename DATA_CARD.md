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

## RAID and human writing evaluation

Source licensing, file revisions, selection criteria and measured counts will be documented when those acquisition components are validated. Until then, no RAID or learner-corpus material is claimed as acquired or used.
