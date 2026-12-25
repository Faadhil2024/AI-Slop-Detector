"""Assign audited leakage groups to development and locked test partitions."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from scripts.group_documents import read_verified_records
from scripts.prepare_wikipedia import file_sha256, stable_id


PARTITIONS = ("train", "validation", "calibration", "threshold", "test")


def validate_config(config: dict) -> None:
    weights = config["seen_domain_group_percentages"]
    if set(weights) != set(PARTITIONS) or any(type(v) is not int or v < 1 for v in weights.values()) or sum(weights.values()) != 100:
        raise ValueError("Split percentages must be positive integers that sum to 100")
    if not config["heldout_domains"] or not config["heldout_generator_families"]:
        raise ValueError("Both domain and generator holdouts are required")
    if config["minimum_threshold_human_groups"] < 1:
        raise ValueError("A positive threshold human-group minimum is required")


def allocate_counts(n: int, weights: dict[str, int]) -> dict[str, int]:
    counts = {name: n * weights[name] // 100 for name in PARTITIONS}
    order = sorted(PARTITIONS, key=lambda name: (-(n * weights[name] % 100), PARTITIONS.index(name)))
    for name in order[:n - sum(counts.values())]:
        counts[name] += 1
    return counts


def assign_groups(rows: list[dict], index: dict[str, dict], config: dict) -> dict[str, str]:
    held_domains = set(config["heldout_domains"])
    members = defaultdict(list)
    for row in rows:
        members[index[row["sample_id"]]["leakage_group_id"]].append(row)

    assignments = {}
    strata = defaultdict(list)
    for gid, group_rows in members.items():
        domains = {row["domain"] for row in group_rows}
        if domains & held_domains:
            assignments[gid] = "test"
        else:
            datasets = {row["source_dataset"] for row in group_rows}
            strata[(tuple(sorted(domains)), tuple(sorted(datasets)))].append(gid)

    for group_ids in strata.values():
        ranked = sorted(group_ids, key=lambda gid: stable_id("split-rank", str(config["seed"]), gid))
        counts = allocate_counts(len(ranked), config["seen_domain_group_percentages"])
        start = 0
        for partition in PARTITIONS:
            stop = start + counts[partition]
            for gid in ranked[start:stop]:
                assignments[gid] = partition
            start = stop
    return assignments


def make_split_records(rows: list[dict], index: dict[str, dict], config: dict) -> tuple[dict[str, list[dict]], list[dict]]:
    validate_config(config)
    held_domains = set(config["heldout_domains"])
    held_families = set(config["heldout_generator_families"])
    assignments = assign_groups(rows, index, config)
    splits = {partition: [] for partition in PARTITIONS}
    audit = []
    retained_fingerprints = set()

    for row in sorted(rows, key=lambda item: item["sample_id"]):
        flag = index[row["sample_id"]]
        gid = flag["leakage_group_id"]
        partition = assignments[gid]
        domain_status = "unseen" if row["domain"] in held_domains else "seen"
        generator_status = ("human" if row["label"] == 0 else
                            "unseen" if row["generator_family"] in held_families else "seen")
        reason = None
        if flag["conflicting_label"]:
            reason = "conflicting_exact_text_labels"
        elif partition != "test" and generator_status == "unseen":
            reason = "heldout_generator_in_development_group"
        elif row["text_fingerprint"] in retained_fingerprints:
            reason = "duplicate_exact_text"
        if reason is None:
            retained_fingerprints.add(row["text_fingerprint"])
            splits[partition].append({**row, "leakage_group_id": gid, "partition": partition,
                                      "domain_status": domain_status, "generator_status": generator_status})
        audit.append({"sample_id": row["sample_id"], "source_group_id": row["source_group_id"],
                      "leakage_group_id": gid, "text_fingerprint": row["text_fingerprint"],
                      "partition": partition, "included": reason is None, "exclusion_reason": reason})
    return splits, audit


def audit_split(splits: dict[str, list[dict]], audit: list[dict], config: dict) -> dict:
    by_group, by_source, by_fingerprint = defaultdict(set), defaultdict(set), defaultdict(set)
    for row in audit:
        by_group[row["leakage_group_id"]].add(row["partition"])
        by_source[row["source_group_id"]].add(row["partition"])
        by_fingerprint[row["text_fingerprint"]].add(row["partition"])
    crossings = {"leakage_group_crossings": sum(len(v) != 1 for v in by_group.values()),
                 "source_group_crossings": sum(len(v) != 1 for v in by_source.values()),
                 "exact_fingerprint_crossings": sum(len(v) != 1 for v in by_fingerprint.values())}
    if any(crossings.values()):
        raise ValueError(f"Partition leakage detected: {crossings}")

    held_domains = set(config["heldout_domains"])
    held_families = set(config["heldout_generator_families"])
    partition_counts = {}
    fingerprints = set()
    for name, rows in splits.items():
        if {row["label"] for row in rows} != {0, 1}:
            raise ValueError(f"Partition {name} must contain both labels")
        for row in rows:
            if row["text_fingerprint"] in fingerprints:
                raise ValueError("Repeated exact fingerprint in included rows")
            fingerprints.add(row["text_fingerprint"])
            if name != "test" and (row["domain"] in held_domains or row["generator_family"] in held_families):
                raise ValueError(f"Holdout sample exposed in {name}")
        partition_counts[name] = {
            "records": len(rows), "groups": len({r["leakage_group_id"] for r in rows}),
            "labels": dict(sorted(Counter(str(r["label"]) for r in rows).items())),
            "domains": dict(sorted(Counter(r["domain"] for r in rows).items())),
            "generator_families": dict(sorted(Counter(r["generator_family"] for r in rows).items())),
        }
    threshold_groups = {r["leakage_group_id"] for r in splits["threshold"] if r["label"] == 0}
    if len(threshold_groups) < config["minimum_threshold_human_groups"]:
        raise ValueError(f"Only {len(threshold_groups)} independent threshold human groups; minimum is "
                         f"{config['minimum_threshold_human_groups']}")
    test_panels = {}
    for domain_status in ("seen", "unseen"):
        humans = [r for r in splits["test"] if r["label"] == 0 and r["domain_status"] == domain_status]
        for generator_status in ("seen", "unseen"):
            positives = [r for r in splits["test"] if r["label"] == 1 and r["domain_status"] == domain_status
                         and r["generator_status"] == generator_status]
            if not humans or not positives:
                raise ValueError(f"Empty test panel: {domain_status} domain / {generator_status} generator")
            test_panels[f"{domain_status}_domain_{generator_status}_generator"] = {
                "human_records": len(humans), "generated_records": len(positives),
            }
    excluded = Counter(row["exclusion_reason"] for row in audit if not row["included"])
    return {"input_records": len(audit), "included_records": sum(len(v) for v in splits.values()),
            "excluded_records": dict(sorted(excluded.items())), "partitions": partition_counts,
            "threshold_independent_human_groups": len(threshold_groups), "test_panels": test_panels,
            "crossings": crossings, "note": "Human test samples are reused across generator panels but must not be double-counted in pooled metrics."}


def write_jsonl(path: Path, rows: list[dict]) -> str:
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        digest = file_sha256(temporary)
        temporary.replace(path)
        return digest
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def run_split(config_path: Path, data_dir: Path, output_dir: Path) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    rows, sources = [], []
    for dataset in ("wikipedia", "raid"):
        records, source = read_verified_records(data_dir / f"{dataset}.jsonl", data_dir / f"{dataset}.manifest.json")
        rows.extend(records)
        sources.append(source)
    index_path = data_dir / "group_index.jsonl"
    group_manifest = json.loads((data_dir / "group_index.manifest.json").read_text(encoding="utf-8"))
    if sources != group_manifest["inputs"] or file_sha256(index_path) != group_manifest["index_sha256"]:
        raise ValueError("Grouping index does not match the normalized inputs")
    index_rows = [json.loads(line) for line in index_path.open(encoding="utf-8")]
    index = {row["sample_id"]: row for row in index_rows}
    if len(index) != len(index_rows) or len(index) != len(rows) or set(index) != {row["sample_id"] for row in rows}:
        raise ValueError("Grouping index does not cover every input sample exactly once")
    for row in rows:
        flag = index[row["sample_id"]]
        if flag["source_group_id"] != row["source_group_id"] or flag["text_fingerprint"] != row["text_fingerprint"]:
            raise ValueError("Grouping index metadata differs from normalized records")

    splits, audit = make_split_records(rows, index, config)
    report = audit_split(splits, audit, config)
    output_dir.mkdir(parents=True, exist_ok=True)
    checksums = {name: write_jsonl(output_dir / f"{name}.jsonl", splits[name]) for name in PARTITIONS}
    checksums["split_index"] = write_jsonl(output_dir / "split_index.jsonl", audit)
    report.update(schema_version=1, config=config, group_index_sha256=group_manifest["index_sha256"],
                  source_inputs=sources, output_sha256=checksums)
    (output_dir / "split.manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/split.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    args = parser.parse_args(argv)
    try:
        report = run_split(args.config, args.data_dir, args.output_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Split failed: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
