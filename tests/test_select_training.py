import json
import tempfile
import unittest
from pathlib import Path

from scripts.select_training import RAID_DATASET, WIKI_DATASET, run_selection, select_cohorts, summarize
from scripts.split_documents import write_jsonl


CONFIG = {"seed": 42, "pairs_per_condition": 6,
          "raid_pairs_by_domain": {"abstracts": 3, "reviews": 2},
          "raid_generator_families": ["gpt", "mistral", "mpt"]}


def fixture():
    rows = []
    for dataset, domain, n, families in (
        (WIKI_DATASET, "wikipedia", 8, ["human", "gpt"]),
        (RAID_DATASET, "abstracts", 4, ["human", "gpt", "mistral", "mpt"]),
        (RAID_DATASET, "reviews", 4, ["human", "gpt", "mistral", "mpt"]),
    ):
        for i in range(n):
            group = f"{dataset}-{domain}-{i}"
            for family in families:
                sid = f"{group}-{family}"
                rows.append({"sample_id": sid, "source_dataset": dataset, "source_record_id": group if dataset == WIKI_DATASET else sid,
                             "source_group_id": group, "leakage_group_id": group, "domain": domain,
                             "partition": "train", "domain_status": "seen", "generator_family": family,
                             "generator_status": "human" if family == "human" else "seen", "label": int(family != "human")})
    return rows


class SelectTrainingTests(unittest.TestCase):
    def test_size_matching_and_shared_wikipedia_pairs(self):
        cohorts, selection = select_cohorts(fixture(), CONFIG)
        for pairs in cohorts.values():
            report = summarize(pairs)
            self.assertEqual(report["records"], 12)
            self.assertEqual(report["labels"], {"0": 6, "1": 6})
        self.assertEqual(selection["shared_wikipedia_pairs"], 1)
        self.assertEqual(cohorts["wiki_only"][0], cohorts["mixed"][0])
        self.assertEqual(summarize(cohorts["mixed"])["source_datasets"], {WIKI_DATASET: 2, RAID_DATASET: 10})

    def test_raid_family_and_domain_coverage(self):
        cohorts, _ = select_cohorts(fixture(), CONFIG)
        counts = summarize(cohorts["mixed"])["raid_generated_by_domain_family"]
        self.assertEqual(counts["abstracts"], {"gpt": 1, "mistral": 1, "mpt": 1})
        self.assertEqual(sum(counts["reviews"].values()), 2)
        self.assertEqual(len(counts["reviews"]), 2)

    def test_input_order_does_not_change_cohort(self):
        rows = fixture()
        self.assertEqual(select_cohorts(rows, CONFIG), select_cohorts(list(reversed(rows)), CONFIG))

    def test_rejects_evaluation_or_unseen_samples(self):
        for field, value in [("partition", "test"), ("domain_status", "unseen"), ("generator_status", "unseen")]:
            rows = fixture()
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Only seen-domain"):
                select_cohorts(rows, CONFIG)

    def test_incomplete_pairs_are_excluded(self):
        cohorts, selection = select_cohorts(fixture()[1:], CONFIG)
        self.assertEqual(selection["eligible_wikipedia_pairs"], 7)
        self.assertEqual(len(cohorts["wiki_only"]), 6)

    def test_insufficient_eligible_groups_fails_instead_of_silently_rebalancing(self):
        with self.assertRaisesRegex(ValueError, "complete RAID groups"):
            select_cohorts(fixture(), {**CONFIG, "pairs_per_condition": 8, "raid_pairs_by_domain": {"abstracts": 5}})

    def test_rejects_unrelated_pairs_and_duplicate_ids(self):
        rows = fixture()
        rows[1]["leakage_group_id"] = "unrelated"
        with self.assertRaisesRegex(ValueError, "Unrelated pair"):
            select_cohorts(rows, CONFIG)
        rows = fixture()
        with self.assertRaisesRegex(ValueError, "Duplicate training sample ID"):
            select_cohorts(rows + [rows[0]], CONFIG)

    def test_reads_only_verified_training_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split_dir = root / "splits"
            split_dir.mkdir()
            train = split_dir / "train.jsonl"
            digest = write_jsonl(train, fixture())
            (split_dir / "split.manifest.json").write_text(json.dumps({"output_sha256": {"train": digest}}), encoding="utf-8")
            config_path = root / "config.json"
            config_path.write_text(json.dumps(CONFIG), encoding="utf-8")
            first = run_selection(config_path, split_dir, root / "first")
            second = run_selection(config_path, split_dir, root / "second")
            self.assertEqual(first, second)
            window_manifest = {"output_sha256": {"train": digest}, "input_representation": "shared_wordpiece_prefix_v1",
                               "crossings_after": {"window_fingerprint": 1, "input_ids_sha256": 0}, "tokenizer_sha256": "fixture"}
            (split_dir / "split.manifest.json").write_text(json.dumps(window_manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "leakage audit"):
                run_selection(config_path, split_dir, root / "failed-window-audit")
            window_manifest["crossings_after"]["window_fingerprint"] = 0
            (split_dir / "split.manifest.json").write_text(json.dumps(window_manifest), encoding="utf-8")
            passed = run_selection(config_path, split_dir, root / "windowed")
            self.assertEqual(passed["input_representation"], "shared_wordpiece_prefix_v1")
            self.assertEqual(passed["tokenizer_sha256"], "fixture")
            with train.open("a", encoding="utf-8") as stream:
                stream.write("{}\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                run_selection(config_path, split_dir, root / "third")


if __name__ == "__main__":
    unittest.main()
