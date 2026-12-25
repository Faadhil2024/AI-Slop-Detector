import unittest

from scripts.prepare_wikipedia import fingerprint
from scripts.split_documents import PARTITIONS, allocate_counts, audit_split, make_split_records


CONFIG = {
    "seed": 42,
    "seen_domain_group_percentages": {"train": 40, "validation": 10, "calibration": 10, "threshold": 20, "test": 20},
    "heldout_domains": ["books", "recipes"],
    "heldout_generator_families": ["llama", "cohere"],
    "minimum_threshold_human_groups": 1,
}


def fixture():
    rows, index = [], {}
    for i in range(12):
        domain = "reviews" if i < 10 else "books"
        for family in ("human", "gpt", "llama", "cohere"):
            sid = f"{i}-{family}"
            digest = fingerprint(sid)
            gid = f"group-{i}"
            rows.append({"sample_id": sid, "source_group_id": gid, "source_dataset": "fixture", "domain": domain,
                         "generator_family": family, "label": int(family != "human"), "text_fingerprint": digest,
                         "text": sid})
            index[sid] = {"leakage_group_id": gid, "conflicting_label": False}
    return rows, index


class SplitDocumentsTests(unittest.TestCase):
    def test_allocation_rounding_preserves_total(self):
        for n in range(1, 20):
            counts = allocate_counts(n, CONFIG["seen_domain_group_percentages"])
            self.assertEqual(sum(counts.values()), n)
            self.assertEqual(set(counts), set(PARTITIONS))

    def test_heldout_families_and_domains_stay_in_test(self):
        rows, index = fixture()
        splits, audit = make_split_records(rows, index, CONFIG)
        report = audit_split(splits, audit, CONFIG)
        for name in PARTITIONS[:-1]:
            self.assertTrue(all(r["domain"] != "books" and r["generator_family"] not in {"llama", "cohere"} for r in splits[name]))
        self.assertEqual(report["crossings"], {"leakage_group_crossings": 0, "source_group_crossings": 0,
                                               "exact_fingerprint_crossings": 0})
        self.assertEqual(len(report["test_panels"]), 4)

    def test_partition_assignment_is_order_independent(self):
        rows, index = fixture()
        self.assertEqual(make_split_records(rows, index, CONFIG), make_split_records(list(reversed(rows)), index, CONFIG))

    def test_conflicting_labels_are_excluded_from_all_partitions(self):
        rows, index = fixture()
        index["0-gpt"]["conflicting_label"] = True
        _, audit = make_split_records(rows, index, CONFIG)
        flag = next(row for row in audit if row["sample_id"] == "0-gpt")
        self.assertFalse(flag["included"])
        self.assertEqual(flag["exclusion_reason"], "conflicting_exact_text_labels")

    def test_duplicate_exact_text_is_retained_once(self):
        rows, index = fixture()
        original = rows[0]
        duplicate = {**original, "sample_id": "0-human-copy"}
        index[duplicate["sample_id"]] = dict(index[original["sample_id"]])
        _, audit = make_split_records(rows + [duplicate], index, CONFIG)
        self.assertEqual(sum(row["exclusion_reason"] == "duplicate_exact_text" for row in audit), 1)

    def test_crossing_source_group_fails_audit(self):
        rows, index = fixture()
        splits, audit = make_split_records(rows, index, CONFIG)
        audit[0]["partition"] = "test" if audit[0]["partition"] != "test" else "train"
        with self.assertRaisesRegex(ValueError, "Partition leakage"):
            audit_split(splits, audit, CONFIG)

    def test_threshold_requires_minimum_independent_human_groups(self):
        rows, index = fixture()
        splits, audit = make_split_records(rows, index, CONFIG)
        with self.assertRaisesRegex(ValueError, "independent threshold human groups"):
            audit_split(splits, audit, {**CONFIG, "minimum_threshold_human_groups": 1000})


if __name__ == "__main__":
    unittest.main()
