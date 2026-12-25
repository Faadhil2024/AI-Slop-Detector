"""Acquire and normalize the pinned Wikipedia human/AI paired dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen


DATASET = "gouwsxander/wikipedia-human-ai"
REVISION = "16d0413462f4527e01aa47ff853fbf5454cdadd1"
EXPECTED_SHA256 = "1a3e3fe05c5ebe059ea749bc920dd90cfbfe27008afbf0345c2fbd63a69d4bfb"
SOURCE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/wikipedia.jsonl"
MAX_DOWNLOAD_BYTES = 32 * 1024**2


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(text: str) -> str:
    # Canonical fingerprints aid duplicate detection without changing model inputs.
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def title_key(title: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", title).replace("_", " ").casefold().split())


def stable_id(prefix: str, *parts: str) -> str:
    encoded = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(encoded).hexdigest()}"


def download_pinned(destination: Path) -> None:
    if destination.exists():
        if file_sha256(destination) != EXPECTED_SHA256:
            raise ValueError(f"Existing file checksum does not match the pinned dataset: {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
            with urlopen(SOURCE_URL, timeout=30) as response:
                size = 0
                while chunk := response.read(256 * 1024):
                    size += len(chunk)
                    if size > MAX_DOWNLOAD_BYTES:
                        raise ValueError("Download exceeded the configured size limit")
                    stream.write(chunk)
        if file_sha256(temporary) != EXPECTED_SHA256:
            raise ValueError("Downloaded file checksum does not match the pinned dataset")
        temporary.replace(destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def normalize_pair(row: object, line_number: int) -> list[dict]:
    if not isinstance(row, dict):
        raise ValueError(f"Line {line_number}: expected a JSON object")
    values = {}
    for field in ("page_title", "human_text", "ai_text"):
        value = row.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Line {line_number}: {field} must be a nonempty string")
        values[field] = value

    title = values["page_title"].strip()
    key = title_key(title)
    human, ai = values["human_text"], values["ai_text"]
    human_hash, ai_hash = fingerprint(human), fingerprint(ai)
    pair_id = stable_id("wiki-pair", key, human_hash, ai_hash)
    article_id = stable_id("wiki-article", key)
    source_url = "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="()_-")
    shared = {
        "schema_version": 1,
        "source_dataset": DATASET,
        "source_revision": REVISION,
        "source_record_id": pair_id,
        "source_group_id": article_id,
        "source_key": key,
        "source_title": title,
        "source_url": source_url,
        "domain": "wikipedia",
    }
    examples = []
    for label, text, generator, family, digest in (
        (0, human, "human", "human", human_hash),
        (1, ai, "gpt-5-nano", "gpt", ai_hash),
    ):
        examples.append({**shared, "sample_id": f"{pair_id}:{label}", "label": label, "text": text,
                         "text_fingerprint": digest, "generator": generator, "generator_family": family})
    return examples


def prepare_file(input_path: Path, output_path: Path, manifest_path: Path, *, limit: int | None = None,
                 expected_sha256: str = EXPECTED_SHA256) -> dict:
    if limit is not None and limit <= 0:
        raise ValueError("Pair limit must be positive")
    paths = {p.resolve() for p in (input_path, output_path, manifest_path)}
    if len(paths) != 3:
        raise ValueError("Input, output and manifest must be separate files")
    actual_sha = file_sha256(input_path)
    if actual_sha != expected_sha256:
        raise ValueError("Input checksum does not match the expected dataset")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    groups, pairs = set(), set()
    counts = Counter()
    blank_lines = duplicate_pairs = identical_pairs = scanned = 0
    temporary = None
    try:
        with input_path.open(encoding="utf-8") as source, NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=output_path.parent, delete=False
        ) as target:
            temporary = Path(target.name)
            for line_number, line in enumerate(source, start=1):
                if limit is not None and len(pairs) >= limit:
                    break
                if not line.strip():
                    blank_lines += 1
                    continue
                scanned += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Line {line_number}: malformed JSON") from exc
                examples = normalize_pair(row, line_number)
                first, second = examples
                if first["text_fingerprint"] == second["text_fingerprint"]:
                    identical_pairs += 1
                    continue
                pair_id = first["source_record_id"]
                if pair_id in pairs:
                    duplicate_pairs += 1
                    continue
                pairs.add(pair_id)
                groups.add(first["source_group_id"])
                for example in examples:
                    target.write(json.dumps(example, ensure_ascii=False, sort_keys=True) + "\n")
                    counts[str(example["label"])] += 1

        if not pairs:
            raise ValueError("No valid, distinguishable human/AI pairs were found")
        manifest = {
            "schema_version": 1,
            "source_dataset": DATASET,
            "source_revision": REVISION,
            "source_download_url": SOURCE_URL,
            "input_sha256": actual_sha,
            "normalized_sha256": file_sha256(temporary),
            "pair_limit": limit,
            "source_rows_scanned": scanned,
            "blank_lines_skipped": blank_lines,
            "duplicate_pairs_skipped": duplicate_pairs,
            "identical_text_pairs_skipped": identical_pairs,
            "pairs": len(pairs),
            "article_groups": len(groups),
            "records": sum(counts.values()),
            "label_counts": dict(sorted(counts.items())),
            "grouping": "canonical Wikipedia article title; cross-dataset grouping remains a later step",
            "license_note": "Upstream dataset card declares MIT; Wikipedia article text retains its source terms.",
        }
        temporary.replace(output_path)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return manifest
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/wikipedia.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/wikipedia.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/wikipedia.manifest.json"))
    parser.add_argument("--download", action="store_true", help="download the pinned source if it is not already present")
    parser.add_argument("--limit", type=int, help="limit accepted pairs for a smoke test; omit for full preparation")
    args = parser.parse_args(argv)
    try:
        if args.download:
            download_pinned(args.input)
        report = prepare_file(args.input, args.output, args.manifest, limit=args.limit)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Preparation failed: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
