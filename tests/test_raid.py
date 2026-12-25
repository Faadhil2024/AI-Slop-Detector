import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_raid import FAMILIES, REQUIRED_FIELDS, eligible_family, prepare_file, source_key


MODELS = ("chatgpt", "mistral-chat", "mpt", "llama-chat", "cohere-chat")


def fixture_group(anchor: str, domain: str = "wiki") -> list[dict]:
    human = {"id": anchor, "adv_source_id": anchor, "source_id": anchor, "model": "human",
             "decoding": "", "repetition_penalty": "", "attack": "none", "domain": domain,
             "title": f"Synthetic source {anchor}", "generation": f"A human passage about {anchor}."}
    generated = [{**human, "id": f"{anchor}-{model}", "model": model, "decoding": "sampling",
                  "repetition_penalty": "no", "generation": f"A generated passage by {model} about {anchor}."}
                 for model in MODELS]
    return [human, *generated]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(REQUIRED_FIELDS))
        writer.writeheader()
        writer.writerows(rows)


class RaidTests(unittest.TestCase):
    def test_family_mapping_excludes_attack_and_decoding_shift(self):
        row = fixture_group("a")[1]
        self.assertEqual(eligible_family(row), "gpt")
        self.assertIsNone(eligible_family({**row, "attack": "paraphrase"}))
        self.assertIsNone(eligible_family({**row, "decoding": "greedy"}))
        self.assertIsNone(eligible_family({**row, "repetition_penalty": "yes"}))

    def test_generated_source_links_to_human_anchor(self):
        human, generated, *_ = fixture_group("a")
        self.assertEqual(source_key(human), source_key(generated))

    def test_complete_group_is_one_human_and_five_families(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output, manifest = (Path(folder) / name for name in ("raid.csv", "raid.jsonl", "manifest.json"))
            write_csv(source, fixture_group("a") + fixture_group("b"))
            report = prepare_file(source, output, manifest, group_count=2, domains=("wiki",))
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(report["records"], 12)
            self.assertEqual(report["label_counts"], {"0": 2, "1": 10})
            self.assertEqual(report["domain_counts"], {"wikipedia": 12})
            for gid in {row["source_group_id"] for row in rows}:
                group = [row for row in rows if row["source_group_id"] == gid]
                self.assertEqual({row["generator_family"] for row in group}, {"human", *FAMILIES})

    def test_selection_is_independent_of_csv_row_order(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            rows = fixture_group("a") + fixture_group("b") + fixture_group("c")
            # Different bytes imply a different snapshot hash, but the sampled IDs should match.
            selected = []
            for number, order in enumerate((rows, list(reversed(rows)))):
                source, output, manifest = (base / f"{number}-{name}" for name in ("raid.csv", "raid.jsonl", "manifest.json"))
                write_csv(source, order)
                prepare_file(source, output, manifest, group_count=2, domains=("wiki",))
                selected.append([json.loads(line)["sample_id"] for line in output.read_text(encoding="utf-8").splitlines()])
            self.assertEqual(selected[0], selected[1])

    def test_incomplete_group_cannot_satisfy_quota(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output, manifest = (Path(folder) / name for name in ("raid.csv", "raid.jsonl", "manifest.json"))
            write_csv(source, fixture_group("a")[:-1])
            with self.assertRaisesRegex(ValueError, "only 0 complete groups"):
                prepare_file(source, output, manifest, group_count=1, domains=("wiki",))
            self.assertFalse(output.exists())

    def test_snapshot_checksum_mismatch_blocks_preparation(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output, manifest = (Path(folder) / name for name in ("raid.csv", "raid.jsonl", "manifest.json"))
            write_csv(source, fixture_group("a"))
            with self.assertRaisesRegex(ValueError, "checksum"):
                prepare_file(source, output, manifest, group_count=1, domains=("wiki",), expected_sha256="wrong")
            self.assertFalse(output.exists())

    def test_identical_human_and_ai_candidate_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output, manifest = (Path(folder) / name for name in ("raid.csv", "raid.jsonl", "manifest.json"))
            rows = fixture_group("a")
            rows[1]["generation"] = rows[0]["generation"]
            write_csv(source, rows)
            with self.assertRaisesRegex(ValueError, "lacks distinguishable representatives"):
                prepare_file(source, output, manifest, group_count=1, domains=("wiki",))
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
