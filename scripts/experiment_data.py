"""Load verified model-ready training cohorts and the common validation set."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from scripts.prepare_wikipedia import file_sha256, fingerprint
from scripts.prepare_windows import KEYS, REPRESENTATION, token_fingerprint


CONDITIONS = ("wiki_only", "mixed")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def verify_file(path: Path, expected: str) -> str:
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"Checksum mismatch: {path}")
    return actual


def verify_development_rows(rows: list[dict], partition: str, window_config: dict) -> None:
    seen = set()
    for row in rows:
        if row["sample_id"] in seen:
            raise ValueError(f"Repeated sample ID in {partition}")
        seen.add(row["sample_id"])
        if (row["partition"] != partition or row["domain_status"] != "seen" or
                (row["label"], row["generator_status"]) not in ((0, "human"), (1, "seen"))):
            raise ValueError(f"Invalid or held-out example in {partition}")
        ids = row["input_ids"]
        if (not row["text"].strip() or not 3 <= len(ids) <= window_config["max_length"] or
                ids[0] != window_config["cls_id"] or ids[-1] != window_config["sep_id"] or
                any(type(i) is not int or not 0 <= i < window_config["vocab_size"] for i in ids) or
                token_fingerprint(ids) != row["input_ids_sha256"] or
                fingerprint(row["text"]) != row["window_fingerprint"]):
            raise ValueError(f"Invalid shared input representation in {partition}")


def load_experiment_data(window_dir: Path, cohort_dir: Path, condition: str,
                         smoke_pairs: int | None = None, seed: int = 42) -> tuple[list[dict], list[dict], dict]:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown training condition: {condition}")
    window_manifest = json.loads((window_dir / "split.manifest.json").read_text(encoding="utf-8"))
    cohort_manifest = json.loads((cohort_dir / "cohorts.manifest.json").read_text(encoding="utf-8"))
    if (window_manifest.get("input_representation") != REPRESENTATION or
            window_manifest.get("crossings_after") != dict.fromkeys(KEYS, 0) or
            cohort_manifest.get("input_representation") != REPRESENTATION or
            cohort_manifest["tokenizer_sha256"] != window_manifest["tokenizer_sha256"]):
        raise ValueError("Cohorts must be generated from audited model-ready windows")
    # Training code deliberately opens only train, validation and the selected pair index.
    train_path, val_path = window_dir / "train.jsonl", window_dir / "validation.jsonl"
    train_hash = verify_file(train_path, window_manifest["output_sha256"]["train"])
    val_hash = verify_file(val_path, window_manifest["output_sha256"]["validation"])
    if cohort_manifest["input_train_sha256"] != train_hash:
        raise ValueError("Cohort index belongs to a different training split")
    summary = cohort_manifest["cohorts"][condition]
    index_path = cohort_dir / f"{condition}.jsonl"
    index_hash = verify_file(index_path, summary["pair_index_sha256"])
    all_train, validation, pair_index = read_jsonl(train_path), read_jsonl(val_path), read_jsonl(index_path)
    config = window_manifest["window_config"]
    verify_development_rows(all_train, "train", config)
    verify_development_rows(validation, "validation", config)
    if (len(all_train) != window_manifest["partitions"]["train"]["records"] or
            len(validation) != window_manifest["partitions"]["validation"]["records"]):
        raise ValueError("Window row counts differ from manifest")
    by_id = {r["sample_id"]: r for r in all_train}
    pairs = []
    for item in pair_index:
        human, generated = by_id[item["human_sample_id"]], by_id[item["generated_sample_id"]]
        if (human["label"], generated["label"]) != (0, 1) or any(
                human[key] != generated[key] for key in ("source_dataset", "source_group_id", "leakage_group_id", "domain")):
            raise ValueError("Cohort contains an invalid human/generated pair")
        pairs.append((human, generated))
    selected = [r for pair in pairs for r in pair]
    if len({r["sample_id"] for r in selected}) != len(selected):
        raise ValueError("Cohort contains repeated samples")
    counts = dict(sorted(Counter(str(r["label"]) for r in selected).items()))
    if (len(pairs) != summary["pairs"] or len(selected) != summary["records"] or counts != summary["labels"] or
            dict(Counter(r["source_dataset"] for r in selected)) != summary["source_datasets"]):
        raise ValueError("Selected samples do not match the cohort manifest")
    for key in ("sample_id", "leakage_group_id", "source_group_id", "window_fingerprint", "input_ids_sha256"):
        if {r[key] for r in selected} & {r[key] for r in validation}:
            raise ValueError(f"Training/validation leakage: {key}")
    if smoke_pairs is not None:
        if not 2 <= smoke_pairs <= len(pairs):
            raise ValueError("Smoke test requires at least two pairs and cannot exceed the cohort")
        rng = random.Random(seed)
        selected = [r for pair in rng.sample(pairs, smoke_pairs) for r in pair]
        # Keep smoke validation balanced; full experiments always use every validation row.
        by_label = {label: [r for r in validation if r["label"] == label] for label in (0, 1)}
        n = min(smoke_pairs, len(by_label[0]), len(by_label[1]))
        validation = [r for label in (0, 1) for r in rng.sample(by_label[label], n)]
    lineage = {"input_representation": REPRESENTATION, "tokenizer_sha256": window_manifest["tokenizer_sha256"],
               "window_config": config, "window_train_sha256": train_hash, "window_validation_sha256": val_hash,
               "pair_index_sha256": index_hash, "cohort_manifest_sha256": file_sha256(cohort_dir / "cohorts.manifest.json")}
    return selected, validation, lineage
