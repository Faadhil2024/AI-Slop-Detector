"""Prepare identical text windows for both detectors and audit representation leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

from scripts.prepare_wikipedia import file_sha256, fingerprint
from scripts.split_documents import PARTITIONS, write_jsonl


REPRESENTATION = "shared_wordpiece_prefix_v1"
PRIORITY = tuple(reversed(PARTITIONS))
KEYS = ("window_fingerprint", "input_ids_sha256")


def token_fingerprint(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()


def load_tokenizer(path: Path, config: dict):
    from tokenizers import Tokenizer

    if not path.is_file():
        raise FileNotFoundError(f"Missing pinned DistilBERT tokenizer: {path}")
    if file_sha256(path) != config["tokenizer_sha256"]:
        raise ValueError("Tokenizer checksum does not match the configuration")
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    if (tokenizer.get_vocab_size() != config["vocab_size"] or
            tokenizer.token_to_id("[CLS]") != config["cls_id"] or
            tokenizer.token_to_id("[SEP]") != config["sep_id"] or
            tokenizer.encode("").ids != [config["cls_id"], config["sep_id"]]):
        raise ValueError("Tokenizer does not match the expected DistilBERT vocabulary and special tokens")
    return tokenizer


def clip_text(text: str, tokenizer, max_length: int, cls_id: int, sep_id: int) -> dict | None:
    if max_length < 3:
        raise ValueError("max_length must leave room for content and two special tokens")
    full = tokenizer.encode(text, add_special_tokens=False)
    ids = full.ids
    if not ids:
        return None
    budget = max_length - 2
    count = min(budget, len(ids))
    clipped = text
    if len(ids) > budget:
        # Keep the original characters, including case and punctuation, not decoded WordPieces.
        while count > 0 and full.word_ids[count - 1] == full.word_ids[count]:
            count -= 1
        if count == 0:
            count = budget
        while count > 0:
            end = max(stop for _, stop in full.offsets[:count])
            clipped = text[:end]
            if tokenizer.encode(clipped, add_special_tokens=False).ids == ids[:count]:
                break
            count -= 1
        if count == 0:
            raise ValueError("Could not create a prefix that preserves the original WordPiece IDs")
    final = tokenizer.encode(clipped, add_special_tokens=True).ids
    if final != [cls_id, *ids[:count], sep_id] or len(final) > max_length:
        raise ValueError("Clipped text and model token sequence disagree")
    return {"text": clipped, "input_ids": final, "window_fingerprint": fingerprint(clipped),
            "input_ids_sha256": token_fingerprint(final), "window_truncated": len(ids) > budget,
            "original_content_tokens": len(ids)}


def crossing_counts(splits: dict[str, list[dict]]) -> dict[str, int]:
    counts = {}
    for key in KEYS:
        owners = defaultdict(set)
        for partition, rows in splits.items():
            for row in rows:
                owners[row[key]].add(partition)
        counts[key] = sum(len(partitions) > 1 for partitions in owners.values())
    return counts


def remove_crossings(splits: dict[str, list[dict]]) -> tuple[dict, dict]:
    """Keep evaluation precedence; discard lower-priority collisions without using labels."""
    owners = {key: {} for key in KEYS}
    kept = {partition: [] for partition in PARTITIONS}
    removed = Counter()
    for partition in PRIORITY:
        for row in sorted(splits[partition], key=lambda r: r["sample_id"]):
            if any(owners[key].get(row[key], partition) != partition for key in KEYS):
                removed[partition] += 1
                continue
            for key in KEYS:
                owners[key][row[key]] = partition
            kept[partition].append(row)
    if any(crossing_counts(kept).values()):
        raise ValueError("Representation leakage remains after filtering")
    return kept, {p: removed[p] for p in PARTITIONS}


def summarize(rows: list[dict]) -> dict:
    lengths = sorted(len(r["input_ids"]) for r in rows)
    if not lengths or {r["label"] for r in rows} != {0, 1}:
        raise ValueError("Every windowed partition must retain both labels")
    return {
        "records": len(rows), "labels": dict(sorted(Counter(str(r["label"]) for r in rows).items())),
        "groups": len({r["leakage_group_id"] for r in rows}),
        "truncated_records": sum(r["window_truncated"] for r in rows),
        "min_tokens": lengths[0], "max_tokens": lengths[-1],
        "median_tokens": (lengths[(len(lengths) - 1) // 2] + lengths[len(lengths) // 2]) / 2,
        "repeated_window_fingerprints": sum(n > 1 for n in Counter(r["window_fingerprint"] for r in rows).values()),
        "repeated_token_sequences": sum(n > 1 for n in Counter(r["input_ids_sha256"] for r in rows).values()),
    }


def prepare_windows(config_path: Path, tokenizer_path: Path, split_dir: Path, output_dir: Path) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    source_manifest_path = split_dir / "split.manifest.json"
    source = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if output_dir.resolve() == split_dir.resolve():
        raise ValueError("Windowed outputs must not overwrite the original locked splits")
    tokenizer = load_tokenizer(tokenizer_path, config)
    input_digests = {}
    for partition in PARTITIONS:
        digest = file_sha256(split_dir / f"{partition}.jsonl")
        if digest != source["output_sha256"][partition]:
            raise ValueError(f"Split checksum mismatch: {partition}")
        input_digests[partition] = digest
    windows = {p: [] for p in PARTITIONS}
    empty = Counter()
    for partition in PARTITIONS:
        with (split_dir / f"{partition}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["partition"] != partition:
                    raise ValueError("Input row has the wrong partition")
                clipped = clip_text(row["text"], tokenizer, config["max_length"], config["cls_id"], config["sep_id"])
                if clipped is None:
                    empty[partition] += 1
                else:
                    windows[partition].append({**row, **clipped})

    before = crossing_counts(windows)
    kept, excluded = remove_crossings(windows)
    counts = {p: summarize(rows) for p, rows in kept.items()}
    minimum = source["config"]["minimum_threshold_human_groups"]
    threshold_groups = len({r["leakage_group_id"] for r in kept["threshold"] if r["label"] == 0})
    if threshold_groups < minimum:
        raise ValueError(f"Only {threshold_groups} independent threshold human groups after window audit; need {minimum}")
    for domain in ("seen", "unseen"):
        if not any(r["domain_status"] == domain and r["label"] == 0 for r in kept["test"]):
            raise ValueError(f"No human examples in {domain}-domain test panel")
        for family in ("seen", "unseen"):
            if not any(r["domain_status"] == domain and r["generator_status"] == family and r["label"] == 1 for r in kept["test"]):
                raise ValueError(f"Empty {domain}-domain/{family}-generator test panel")
    if excluded["test"]:
        raise ValueError("Final test rows must not be removed due to cross-partition collisions")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_digests = {p: write_jsonl(output_dir / f"{p}.jsonl", kept[p]) for p in PARTITIONS}
    report = {
        "schema_version": 1, "input_representation": REPRESENTATION, "window_config": config,
        "tokenizer_sha256": file_sha256(tokenizer_path), "tokenizers_version": version("tokenizers"),
        "source_split_manifest_sha256": file_sha256(source_manifest_path), "input_sha256": input_digests,
        "config": source["config"], "output_sha256": output_digests, "partitions": counts,
        "crossings_before": before, "crossings_after": crossing_counts(kept),
        "excluded_cross_partition_collisions": excluded, "excluded_empty_windows": {p: empty[p] for p in PARTITIONS},
        "threshold_independent_human_groups": threshold_groups, "partition_priority": list(PRIORITY),
        "note": "Same-partition duplicates are retained and counted; no labels are used to resolve cross-partition collisions. No model scores were computed.",
    }
    (output_dir / "split.manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/input_window.json"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/tokenizer.json"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/windows"))
    args = parser.parse_args()
    print(json.dumps(prepare_windows(args.config, args.tokenizer, args.split_dir, args.output_dir), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
