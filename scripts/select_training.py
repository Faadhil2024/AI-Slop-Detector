"""Select paired, size-matched training cohorts without reading evaluation splits."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.prepare_wikipedia import DATASET as WIKI_DATASET, file_sha256, stable_id
from scripts.prepare_raid import DATASET as RAID_DATASET
from scripts.split_documents import write_jsonl
from scripts.prepare_windows import REPRESENTATION, KEYS


def validate_config(config: dict) -> None:
    total = config["pairs_per_condition"]
    quotas = config["raid_pairs_by_domain"]
    families = config["raid_generator_families"]
    if type(total) is not int or total < 1:
        raise ValueError("pairs_per_condition must be a positive integer")
    if not quotas or any(type(n) is not int or n < 1 for n in quotas.values()):
        raise ValueError("RAID domain quotas must be positive integers")
    if sum(quotas.values()) >= total:
        raise ValueError("Mixed training must retain some Wikipedia pairs")
    if not families or len(set(families)) != len(families) or "human" in families:
        raise ValueError("Specify distinct generated-text families for RAID")


def pair(human: dict, generated: dict) -> tuple[dict, dict]:
    if (human["label"], generated["label"]) != (0, 1):
        raise ValueError("A pair must contain one human and one generated sample")
    for key in ("source_dataset", "source_group_id", "leakage_group_id", "domain"):
        if human[key] != generated[key]:
            raise ValueError(f"Unrelated pair: {key} differs")
    return human, generated


def select_cohorts(rows: list[dict], config: dict) -> tuple[dict, dict]:
    validate_config(config)
    seed = str(config["seed"])
    families = config["raid_generator_families"]
    wiki, raid = defaultdict(list), defaultdict(list)
    ids = set()
    for row in rows:
        if (row["partition"] != "train" or row["domain_status"] != "seen" or
                row["generator_status"] not in ("human", "seen")):
            raise ValueError("Only seen-domain, seen-generator training samples are allowed")
        if row["label"] not in (0, 1) or (row["label"] == 0) != (row["generator_status"] == "human"):
            raise ValueError("Inconsistent training label or generator status")
        if row["sample_id"] in ids:
            raise ValueError("Duplicate training sample ID")
        ids.add(row["sample_id"])
        if row["source_dataset"] == WIKI_DATASET:
            wiki[row["source_record_id"]].append(row)
        elif row["source_dataset"] == RAID_DATASET:
            raid[row["source_group_id"]].append(row)
        else:
            raise ValueError(f"Unknown training source: {row['source_dataset']}")

    wiki_pairs = []
    for key in sorted(wiki, key=lambda k: stable_id("wiki-cohort", seed, k)):
        members = wiki[key]
        if len(members) == 2 and {r["label"] for r in members} == {0, 1}:
            wiki_pairs.append(pair(*sorted(members, key=lambda r: r["label"])))
    total = config["pairs_per_condition"]
    if len(wiki_pairs) < total:
        raise ValueError(f"Only {len(wiki_pairs)} complete Wikipedia pairs; need {total}")

    eligible_raid = defaultdict(list)
    for key in sorted(raid, key=lambda k: stable_id("raid-cohort", seed, k)):
        members = raid[key]
        by_family = {r["generator_family"]: r for r in members}
        if len(members) != len(families) + 1 or set(by_family) != {"human", *families}:
            continue
        human = by_family["human"]
        for family in families:
            pair(human, by_family[family])
        eligible_raid[human["domain"]].append((key, by_family))

    mixed_raid = []
    for domain, quota in sorted(config["raid_pairs_by_domain"].items()):
        candidates = eligible_raid[domain]
        if len(candidates) < quota:
            raise ValueError(f"Only {len(candidates)} complete RAID groups for {domain}; need {quota}")
        # Rotate through a seeded family ordering, keeping coverage balanced within each domain.
        order = sorted(families, key=lambda f: stable_id("family-cohort", seed, domain, f))
        for i, (_, members) in enumerate(candidates[:quota]):
            mixed_raid.append(pair(members["human"], members[order[i % len(order)]]))

    retained_wiki = total - len(mixed_raid)
    cohorts = {"wiki_only": wiki_pairs[:total], "mixed": wiki_pairs[:retained_wiki] + mixed_raid}
    selection = {"eligible_wikipedia_pairs": len(wiki_pairs),
                 "eligible_raid_groups_by_domain": {d: len(v) for d, v in sorted(eligible_raid.items())},
                 "shared_wikipedia_pairs": retained_wiki}
    return cohorts, selection


def summarize(pairs: list[tuple[dict, dict]]) -> dict:
    rows = [r for members in pairs for r in members]
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("A training cohort repeats a sample")
    return {
        "pairs": len(pairs), "records": len(rows),
        "labels": dict(sorted(Counter(str(r["label"]) for r in rows).items())),
        "source_datasets": dict(sorted(Counter(r["source_dataset"] for r in rows).items())),
        "domains": dict(sorted(Counter(r["domain"] for r in rows).items())),
        "generator_families": dict(sorted(Counter(r["generator_family"] for r in rows).items())),
        "leakage_groups": len({r["leakage_group_id"] for r in rows}),
        "raid_generated_by_domain_family": {
            domain: dict(sorted(Counter(r["generator_family"] for r in rows if r["domain"] == domain
                                        and r["source_dataset"] == RAID_DATASET and r["label"] == 1).items()))
            for domain in sorted({r["domain"] for r in rows if r["source_dataset"] == RAID_DATASET})
        },
    }


def run_selection(config_path: Path, split_dir: Path, output_dir: Path) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = json.loads((split_dir / "split.manifest.json").read_text(encoding="utf-8"))
    train = split_dir / "train.jsonl"
    digest = file_sha256(train)
    if digest != manifest["output_sha256"]["train"]:
        raise ValueError("Training split checksum does not match its manifest")
    with train.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    cohorts, selection = select_cohorts(rows, config)
    report = {"schema_version": 1, "config": config, "input_train_sha256": digest,
              "selection": selection, "cohorts": {name: summarize(pairs) for name, pairs in cohorts.items()},
              "note": "Full-text candidate cohorts; shared model input-window and collision audit still required before training."}
    if manifest.get("input_representation") is not None:
        if (manifest["input_representation"] != REPRESENTATION or
                manifest.get("crossings_after") != dict.fromkeys(KEYS, 0)):
            raise ValueError("Training windows must have passed the shared representation leakage audit")
        report.update(input_representation=REPRESENTATION, tokenizer_sha256=manifest["tokenizer_sha256"],
                      note="Matched training cohorts selected from audited shared text windows; original locked partitions are unchanged.")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, pairs in cohorts.items():
        ids = [{"human_sample_id": h["sample_id"], "generated_sample_id": a["sample_id"]} for h, a in pairs]
        report["cohorts"][name]["pair_index_sha256"] = write_jsonl(output_dir / f"{name}.jsonl", ids)
    (output_dir / "cohorts.manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/training_cohorts.json"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/cohorts"))
    args = parser.parse_args()
    print(json.dumps(run_selection(args.config, args.split_dir, args.output_dir), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
