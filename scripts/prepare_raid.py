"""Build a deterministic, source-grouped subset of the labeled clean RAID release."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen

from scripts.prepare_wikipedia import file_sha256, fingerprint, stable_id, title_key


DATASET = "liamdugan/raid"
SOURCE_URL = "https://dataset.raid-bench.xyz/train_none.csv"
DOMAINS = ("wiki", "abstracts", "reviews", "books", "recipes")
MODEL_FAMILIES = {
    "chatgpt": "gpt", "gpt4": "gpt", "gpt3": "gpt", "gpt2": "gpt",
    "mistral": "mistral", "mistral-chat": "mistral",
    "mpt": "mpt", "mpt-chat": "mpt", "llama-chat": "llama",
    "cohere": "cohere", "cohere-chat": "cohere",
}
FAMILIES = tuple(sorted(set(MODEL_FAMILIES.values())))
REQUIRED_FIELDS = {"id", "adv_source_id", "source_id", "model", "decoding", "repetition_penalty",
                   "attack", "domain", "title", "generation"}
MAX_DOWNLOAD_BYTES = 1_200_000_000


def read_rows(path: Path):
    csv.field_size_limit(4 * 1024**2)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_FIELDS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing RAID CSV columns: {', '.join(sorted(missing))}")
        for row in reader:
            if None in row or any(row.get(field) is None for field in REQUIRED_FIELDS):
                raise ValueError(f"Incomplete or malformed CSV record near line {reader.line_num}")
            yield row


def download_clean_release(destination: Path) -> None:
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < 2 * 1024**3:
        raise ValueError("At least 2 GiB of free storage is required for the clean RAID download")
    temporary = None
    try:
        with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
            with urlopen(SOURCE_URL, timeout=60) as response:
                length = response.headers.get("Content-Length")
                expected = int(length) if length and length.isdecimal() else None
                if expected and expected > MAX_DOWNLOAD_BYTES:
                    raise ValueError("Unexpectedly large download; use the clean RAID export only")
                received = 0
                while chunk := response.read(1024**2):
                    received += len(chunk)
                    if received > MAX_DOWNLOAD_BYTES:
                        raise ValueError("Download exceeded the permitted size limit")
                    stream.write(chunk)
                if received == 0 or (expected is not None and received != expected):
                    raise ValueError("Empty or incomplete RAID download")
        # Check the header before making the downloaded snapshot available.
        next(read_rows(temporary), None)
        temporary.replace(destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def source_key(row: dict) -> tuple[str, str]:
    anchor = row["id"] if row["model"] == "human" else row["source_id"]
    if not anchor.strip() or not row["id"].strip():
        raise ValueError("RAID row has a missing sample or human source ID")
    return row["domain"], anchor


def eligible_family(row: dict) -> str | None:
    if row["attack"] != "none" or not row["generation"].strip():
        return None
    if row["model"] == "human":
        return "human"
    if row["decoding"] != "sampling" or row["repetition_penalty"] != "no":
        return None
    return MODEL_FAMILIES.get(row["model"])


def select_groups(input_path: Path, domains: tuple[str, ...], group_count: int, seed: int):
    humans = {}
    available = defaultdict(set)
    scanned = 0
    eligible_counts = Counter()
    for row in read_rows(input_path):
        scanned += 1
        if row["domain"] not in domains:
            continue
        family = eligible_family(row)
        if family is None:
            continue
        key = source_key(row)
        eligible_counts[family] += 1
        if family == "human":
            identity = (fingerprint(row["generation"]), title_key(row["title"]))
            if key in humans and humans[key] != identity:
                raise ValueError(f"Conflicting human records for RAID source {key[1]}")
            humans[key] = identity
        else:
            available[key].add(family)

    complete_counts = {}
    selected = set()
    for domain in domains:
        candidates = [key for key in humans if key[0] == domain and set(FAMILIES) <= available[key]]
        complete_counts[domain] = len(candidates)
        if len(candidates) < group_count:
            raise ValueError(f"Domain {domain}: only {len(candidates)} complete groups for {group_count} requested; "
                             f"eligible family counts: {dict(eligible_counts)}")
        ranked = sorted(candidates, key=lambda key: stable_id("raid-group-rank", str(seed), *key))
        selected.update(ranked[:group_count])
    return selected, humans, complete_counts, scanned


def normalize_row(row: dict, key: tuple[str, str], revision: str, human_title: str) -> dict:
    family = eligible_family(row)
    if family is None:
        raise ValueError("Cannot normalize an ineligible RAID row")
    domain, anchor = key
    title = human_title.strip()
    source_url = ("https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="()_-")
                  if domain == "wiki" else None)
    return {
        "schema_version": 1,
        "source_dataset": DATASET,
        "source_revision": revision,
        "source_record_id": row["id"],
        "source_group_id": stable_id("raid-source", domain, anchor),
        "source_key": title_key(title),
        "source_title": title,
        "source_url": source_url,
        "domain": "wikipedia" if domain == "wiki" else domain,
        "sample_id": stable_id("raid-sample", row["id"]),
        "label": int(family != "human"),
        "text": row["generation"],
        "text_fingerprint": fingerprint(row["generation"]),
        "generator": row["model"],
        "generator_family": family,
        "decoding": row["decoding"] or None,
        "repetition_penalty": row["repetition_penalty"] or None,
        "attack": row["attack"],
        "adversarial_source_id": row["adv_source_id"] or None,
    }


def prepare_file(input_path: Path, output_path: Path, manifest_path: Path, *, group_count: int,
                 seed: int = 42, domains: tuple[str, ...] = DOMAINS, expected_sha256: str | None = None) -> dict:
    if group_count < 1 or not domains or len(set(domains)) != len(domains):
        raise ValueError("A positive group count and unique domains are required")
    if len({path.resolve() for path in (input_path, output_path, manifest_path)}) != 3:
        raise ValueError("Input, output and manifest paths must be distinct")
    digest = file_sha256(input_path)
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError("Input checksum differs from the expected RAID snapshot")
    selected, humans, complete_counts, scanned = select_groups(input_path, domains, group_count, seed)

    # Keep one seeded representative per family for every selected source.
    chosen = defaultdict(dict)
    for row in read_rows(input_path):
        if row["domain"] not in domains:
            continue
        family = eligible_family(row)
        if family is None:
            continue
        key = source_key(row)
        if key not in selected:
            continue
        if family != "human" and fingerprint(row["generation"]) == humans[key][0]:
            continue
        rank = stable_id("raid-sample-rank", str(seed), row["id"])
        previous = chosen[key].get(family)
        if previous is None or rank < previous[0]:
            chosen[key][family] = (rank, row)

    for key in selected:
        missing = {"human", *FAMILIES} - chosen[key].keys()
        if missing:
            raise ValueError(f"Selected source {key[1]} lacks distinguishable representatives: {sorted(missing)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    domain_counts, generator_counts, family_counts, label_counts = Counter(), Counter(), Counter(), Counter()
    ids = set()
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=output_path.parent,
                                delete=False) as stream:
            temporary = Path(stream.name)
            for key in sorted(selected):
                human_title = chosen[key]["human"][1]["title"]
                for family in ("human", *FAMILIES):
                    row = normalize_row(chosen[key][family][1], key, f"sha256:{digest}", human_title)
                    if row["sample_id"] in ids:
                        raise ValueError("Duplicate RAID sample ID in selected subset")
                    ids.add(row["sample_id"])
                    domain_counts[row["domain"]] += 1
                    generator_counts[row["generator"]] += 1
                    family_counts[family] += 1
                    label_counts[str(row["label"])] += 1
                    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        report = {
            "schema_version": 1, "source_dataset": DATASET, "source_download_url": SOURCE_URL,
            "source_partition": "labeled_train_non_adversarial", "input_sha256": digest,
            "normalized_sha256": file_sha256(temporary), "source_rows_scanned": scanned,
            "seed": seed, "groups_per_domain": group_count, "groups": len(selected), "records": len(ids),
            "eligible_complete_groups_per_domain": complete_counts, "label_counts": dict(sorted(label_counts.items())),
            "domain_counts": dict(sorted(domain_counts.items())), "generator_counts": dict(sorted(generator_counts.items())),
            "family_counts": dict(sorted(family_counts.items())),
            "selection": "one human and one seeded clean sampling/no-penalty generation per family per group",
            "license_note": "RAID dataset card declares MIT; underlying source content retains its respective terms.",
        }
        temporary.replace(output_path)
        manifest_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return report
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/raid_train_none.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/raid.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/raid.manifest.json"))
    parser.add_argument("--groups-per-domain", type=int, default=450)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expected-sha256", help="enforce a previously recorded clean-release snapshot hash")
    parser.add_argument("--download", action="store_true", help="download the official clean release (about 802 MB)")
    args = parser.parse_args(argv)
    try:
        if args.download:
            download_clean_release(args.input)
        report = prepare_file(args.input, args.output, args.manifest, group_count=args.groups_per_domain,
                              seed=args.seed, expected_sha256=args.expected_sha256)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"RAID preparation failed: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
