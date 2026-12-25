"""Link source groups, exact duplicates and likely near-duplicates before splitting."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from scripts.prepare_wikipedia import file_sha256, fingerprint, stable_id


SHINGLE_SIZE = 5
SKETCH_SIZE = 16
MIN_SHINGLES = 20
MIN_SHARED_SKETCH = 3
NEAR_THRESHOLD = 0.80
TOKEN_PATTERN = re.compile(r"\w+")
REQUIRED_FIELDS = ("sample_id", "source_group_id", "source_dataset", "domain", "source_key", "text",
                   "text_fingerprint", "label", "generator_family")


class UnionFind:
    def __init__(self, keys):
        self.parent = {key: key for key in keys}
        self.size = {key: 1 for key in keys}

    def find(self, key):
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def union(self, left, right) -> bool:
        a, b = self.find(left), self.find(right)
        if a == b:
            return False
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]
        return True


def word_shingles(text: str) -> frozenset[int]:
    words = TOKEN_PATTERN.findall(unicodedata.normalize("NFKC", text).casefold())
    return frozenset(
        int.from_bytes(hashlib.blake2b(" ".join(words[i:i + SHINGLE_SIZE]).encode("utf-8"), digest_size=8).digest(), "big")
        for i in range(len(words) - SHINGLE_SIZE + 1)
    )


def jaccard(left: frozenset[int], right: frozenset[int]) -> float:
    intersection = len(left & right)
    union = len(left) + len(right) - intersection
    return intersection / union if union else 0.0


def read_verified_records(path: Path, manifest: Path) -> tuple[list[dict], dict]:
    info = json.loads(manifest.read_text(encoding="utf-8"))
    digest = file_sha256(path)
    if digest != info["normalized_sha256"]:
        raise ValueError(f"Normalized input checksum does not match manifest: {path}")
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) != info["records"]:
        raise ValueError(f"Normalized row count does not match manifest: {path}")
    return rows, {"dataset": info["source_dataset"], "records": len(rows), "sha256": digest}


def validate_rows(rows: list[dict]) -> None:
    sample_ids = set()
    for row in rows:
        if not isinstance(row, dict) or any(field not in row for field in REQUIRED_FIELDS):
            raise ValueError("Normalized row is missing required schema fields")
        if row["label"] not in (0, 1) or not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError("Normalized row has an invalid label or text")
        if not row["sample_id"] or not row["source_group_id"] or not row["domain"]:
            raise ValueError("Normalized row has missing identifiers")
        if row["sample_id"] in sample_ids:
            raise ValueError(f"Duplicate sample ID: {row['sample_id']}")
        if row["text_fingerprint"] != fingerprint(row["text"]):
            raise ValueError(f"Invalid text fingerprint: {row['sample_id']}")
        sample_ids.add(row["sample_id"])


def link_near_duplicates(rows: list[dict], groups: UnionFind) -> dict:
    # Bottom-k shingle sketches nominate candidates. Exact shingle Jaccard confirms links.
    index = defaultdict(list)
    sizes = {}
    stats = Counter()

    @lru_cache(maxsize=256)
    def cached_shingles(i: int) -> frozenset[int]:
        return word_shingles(rows[i]["text"])

    for i, row in enumerate(rows):
        current = cached_shingles(i)
        sizes[i] = len(current)
        if len(current) < MIN_SHINGLES:
            stats["short_texts_skipped"] += 1
            continue
        sketch = heapq.nsmallest(SKETCH_SIZE, current)
        candidates = Counter(j for token in sketch for j in index[token])
        for j, count in sorted(candidates.items()):
            if count < MIN_SHARED_SKETCH:
                continue
            if groups.find(row["source_group_id"]) == groups.find(rows[j]["source_group_id"]):
                continue
            if min(len(current), sizes[j]) / max(len(current), sizes[j]) < NEAR_THRESHOLD:
                continue
            stats["candidate_comparisons"] += 1
            if jaccard(current, cached_shingles(j)) >= NEAR_THRESHOLD:
                stats["confirmed_links"] += int(groups.union(row["source_group_id"], rows[j]["source_group_id"]))
        for token in sketch:
            index[token].append(i)
    return {key: stats[key] for key in ("short_texts_skipped", "candidate_comparisons", "confirmed_links")}


def group_documents(rows: list[dict]) -> tuple[list[dict], dict]:
    if not rows:
        raise ValueError("No documents provided")
    validate_rows(rows)
    rows = sorted(rows, key=lambda row: row["sample_id"])
    source_groups = {row["source_group_id"] for row in rows}
    groups = UnionFind(source_groups)
    by_title, by_fingerprint = {}, {}
    fingerprints = defaultdict(set)
    fingerprint_labels = defaultdict(set)
    fingerprint_counts = Counter()
    title_links = exact_links = 0

    for row in rows:
        gid = row["source_group_id"]
        key = (row["domain"], row["source_key"])
        if key[1]:
            title_links += int(groups.union(gid, by_title.setdefault(key, gid)))
        digest = row["text_fingerprint"]
        exact_links += int(groups.union(gid, by_fingerprint.setdefault(digest, gid)))
        fingerprints[digest].add(gid)
        fingerprint_labels[digest].add(row["label"])
        fingerprint_counts[digest] += 1

    near_stats = link_near_duplicates(rows, groups)
    members = defaultdict(list)
    for gid in source_groups:
        members[groups.find(gid)].append(gid)
    component_ids = {root: stable_id("leakage-group", *sorted(ids)) for root, ids in members.items()}
    flags = []
    domains_by_component = defaultdict(set)
    samples_by_component = Counter()
    conflict_count = 0
    for row in rows:
        gid = row["source_group_id"]
        digest = row["text_fingerprint"]
        component = component_ids[groups.find(gid)]
        conflict = len(fingerprint_labels[digest]) > 1
        conflict_count += int(conflict)
        domains_by_component[component].add(row["domain"])
        samples_by_component[component] += 1
        flags.append({"sample_id": row["sample_id"], "source_group_id": gid, "leakage_group_id": component,
                      "text_fingerprint": digest, "conflicting_label": conflict,
                      "exact_duplicate": fingerprint_counts[digest] > 1})

    report = {
        "schema_version": 1, "records": len(rows), "original_source_groups": len(source_groups),
        "leakage_groups": len(members), "title_links": title_links, "exact_duplicate_links": exact_links,
        "duplicate_fingerprints_across_source_groups": sum(len(ids) > 1 for ids in fingerprints.values()),
        "duplicate_fingerprints": sum(count > 1 for count in fingerprint_counts.values()),
        "conflicting_label_fingerprints": sum(len(labels) > 1 for labels in fingerprint_labels.values()),
        "conflicting_label_records": conflict_count,
        "near_duplicate": {"word_shingle_size": SHINGLE_SIZE, "sketch_size": SKETCH_SIZE,
                           "min_shared_sketch": MIN_SHARED_SKETCH, "min_shingles": MIN_SHINGLES,
                           "jaccard_threshold": NEAR_THRESHOLD, **near_stats},
        "cross_domain_groups": sum(len(domains) > 1 for domains in domains_by_component.values()),
        "largest_group_records": max(samples_by_component.values()),
        "note": "Near-duplicate search is approximate; exact fingerprints and title linkage are exhaustive.",
    }
    return flags, report


def build_index(inputs: list[tuple[Path, Path]], output: Path, manifest: Path) -> dict:
    all_paths = [path.resolve() for pair in inputs for path in pair] + [output.resolve(), manifest.resolve()]
    if len(set(all_paths)) != len(all_paths):
        raise ValueError("Input files, input manifests and output paths must be distinct")
    all_rows, sources = [], []
    for path, source_manifest in inputs:
        rows, source = read_verified_records(path, source_manifest)
        all_rows.extend(rows)
        sources.append(source)
    index, report = group_documents(all_rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            for row in index:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
        report.update(inputs=sources, index_sha256=file_sha256(temporary))
        temporary.replace(output)
        manifest.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return report
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wikipedia", type=Path, default=Path("data/processed/wikipedia.jsonl"))
    parser.add_argument("--wikipedia-manifest", type=Path, default=Path("data/processed/wikipedia.manifest.json"))
    parser.add_argument("--raid", type=Path, default=Path("data/processed/raid.jsonl"))
    parser.add_argument("--raid-manifest", type=Path, default=Path("data/processed/raid.manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/group_index.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/group_index.manifest.json"))
    args = parser.parse_args(argv)
    try:
        report = build_index([(args.wikipedia, args.wikipedia_manifest), (args.raid, args.raid_manifest)],
                             args.output, args.manifest)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Grouping failed: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
