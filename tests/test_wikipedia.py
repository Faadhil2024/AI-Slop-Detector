import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.prepare_wikipedia import download_pinned, file_sha256, fingerprint, normalize_pair, prepare_file


FIXTURE = {"page_title": "Synthetic City", "human_text": "The station opened in 1900.\nPassengers arrived.",
           "ai_text": "The railway station began operating in 1900, serving travellers."}


class WikipediaTests(unittest.TestCase):
    def test_pair_labels_group_and_original_text(self):
        human, ai = normalize_pair(FIXTURE, 1)
        self.assertEqual((human["label"], ai["label"]), (0, 1))
        self.assertEqual(human["source_group_id"], ai["source_group_id"])
        self.assertEqual(human["source_record_id"], ai["source_record_id"])
        self.assertNotEqual(human["sample_id"], ai["sample_id"])
        self.assertEqual(human["text"], FIXTURE["human_text"])
        self.assertEqual(ai["generator_family"], "gpt")

    def test_same_article_different_paragraphs_share_group(self):
        first = normalize_pair(FIXTURE, 1)[0]
        second = normalize_pair({**FIXTURE, "page_title": "  synthetic_city  ", "human_text": "Another paragraph."}, 2)[0]
        self.assertEqual(first["source_group_id"], second["source_group_id"])
        self.assertNotEqual(first["source_record_id"], second["source_record_id"])

    def test_fingerprint_normalizes_case_and_whitespace(self):
        self.assertEqual(fingerprint("A  line\nBREAK"), fingerprint("a line break"))

    def test_required_fields_reject_malformed_records(self):
        with self.assertRaisesRegex(ValueError, "Line 7: ai_text"):
            normalize_pair({**FIXTURE, "ai_text": " "}, 7)

    def test_preparation_counts_duplicates_and_identical_pairs(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output, manifest = (Path(folder) / name for name in ("input.jsonl", "output.jsonl", "manifest.json"))
            source.write_text("\n".join(json.dumps(row) for row in [FIXTURE, FIXTURE,
                {**FIXTURE, "human_text": "Identical", "ai_text": "identical"},
                {**FIXTURE, "human_text": "Train services expanded."}]) + "\n", encoding="utf-8")
            report = prepare_file(source, output, manifest, expected_sha256=file_sha256(source))
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 4)
            self.assertEqual(report["pairs"], 2)
            self.assertEqual(report["article_groups"], 1)
            self.assertEqual(report["label_counts"], {"0": 2, "1": 2})
            self.assertEqual(report["duplicate_pairs_skipped"], 1)
            self.assertEqual(report["identical_text_pairs_skipped"], 1)
            self.assertEqual(report["normalized_sha256"], file_sha256(output))

    def test_checksum_mismatch_stops_before_output(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output, manifest = (Path(folder) / name for name in ("input.jsonl", "output.jsonl", "manifest.json"))
            source.write_text(json.dumps(FIXTURE), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                prepare_file(source, output, manifest)
            self.assertFalse(output.exists())

    def test_bad_json_does_not_publish_partial_output(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output, manifest = (Path(folder) / name for name in ("input.jsonl", "output.jsonl", "manifest.json"))
            source.write_text(json.dumps(FIXTURE) + "\n{bad json\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Line 2"):
                prepare_file(source, output, manifest, expected_sha256=file_sha256(source))
            self.assertFalse(output.exists())
            self.assertFalse(manifest.exists())

    def test_smoke_limit_is_in_pairs_not_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output, manifest = (Path(folder) / name for name in ("input.jsonl", "output.jsonl", "manifest.json"))
            source.write_text(json.dumps(FIXTURE) + "\n" + json.dumps({**FIXTURE, "human_text": "Different"}) + "\n", encoding="utf-8")
            report = prepare_file(source, output, manifest, limit=1, expected_sha256=file_sha256(source))
            self.assertEqual((report["pairs"], report["records"], report["pair_limit"]), (1, 2, 1))

    def test_download_verifies_checksum_and_reuses_file(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "download.jsonl"
            payload = json.dumps(FIXTURE).encode("utf-8")
            reference = Path(folder) / "reference.jsonl"
            reference.write_bytes(payload)
            with patch("scripts.prepare_wikipedia.EXPECTED_SHA256", file_sha256(reference)), \
                 patch("scripts.prepare_wikipedia.urlopen", return_value=io.BytesIO(payload)) as request:
                download_pinned(destination)
                download_pinned(destination)
                request.assert_called_once()
            self.assertEqual(destination.read_bytes(), payload)

    def test_bad_download_leaves_no_destination(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "download.jsonl"
            with patch("scripts.prepare_wikipedia.urlopen", return_value=io.BytesIO(b"wrong bytes")):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    download_pinned(destination)
            self.assertFalse(destination.exists())
            self.assertEqual(list(Path(folder).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
