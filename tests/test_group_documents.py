import unittest

from scripts.group_documents import UnionFind, group_documents, jaccard, word_shingles
from scripts.prepare_wikipedia import fingerprint


def sample(sample_id, source_group, title, text, label=0, domain="wikipedia", dataset="fixture"):
    return {"sample_id": sample_id, "source_group_id": source_group, "source_key": title,
            "domain": domain, "text": text, "text_fingerprint": fingerprint(text), "label": label,
            "source_dataset": dataset, "generator_family": "human" if label == 0 else "gpt"}


class GroupDocumentsTests(unittest.TestCase):
    def test_union_find_connects_transitive_links(self):
        groups = UnionFind(["a", "b", "c"])
        self.assertTrue(groups.union("a", "b"))
        self.assertTrue(groups.union("b", "c"))
        self.assertEqual(groups.find("a"), groups.find("c"))
        self.assertFalse(groups.union("a", "c"))

    def test_titles_and_exact_duplicates_link_transitively(self):
        rows = [sample("1", "a", "same article", "Original paragraph"),
                sample("2", "b", "same article", "Another paragraph"),
                sample("3", "c", "other article", "Another  PARAGRAPH", dataset="other")]
        index, report = group_documents(rows)
        self.assertEqual(len({row["leakage_group_id"] for row in index}), 1)
        self.assertEqual(report["title_links"], 1)
        self.assertEqual(report["exact_duplicate_links"], 1)

    def test_titles_in_unrelated_domains_do_not_merge_by_title(self):
        rows = [sample("1", "a", "same title", "First text", domain="books"),
                sample("2", "b", "same title", "Second text", domain="reviews")]
        _, report = group_documents(rows)
        self.assertEqual(report["leakage_groups"], 2)

    def test_conflicting_labels_are_marked_but_still_linked(self):
        rows = [sample("1", "a", "one", "Shared words", label=0),
                sample("2", "b", "two", "shared  words", label=1)]
        index, report = group_documents(rows)
        self.assertTrue(all(row["conflicting_label"] for row in index))
        self.assertEqual(report["conflicting_label_records"], 2)
        self.assertEqual(report["leakage_groups"], 1)

    def test_near_copy_is_linked_without_identical_fingerprint(self):
        words = [f"word{i}" for i in range(100)]
        first = " ".join(words)
        words[47] = "replacement"
        second = " ".join(words)
        self.assertGreaterEqual(jaccard(word_shingles(first), word_shingles(second)), 0.8)
        rows = [sample("1", "a", "one", first), sample("2", "b", "two", second)]
        index, report = group_documents(rows)
        self.assertEqual(report["near_duplicate"]["confirmed_links"], 1)
        self.assertEqual(len({row["leakage_group_id"] for row in index}), 1)
        self.assertFalse(any(row["exact_duplicate"] for row in index))

    def test_related_sources_with_distinct_text_remain_grouped(self):
        rows = [sample("1", "a", "one", "First passage"), sample("2", "a", "one", "Another passage", label=1)]
        _, report = group_documents(rows)
        self.assertEqual(report["leakage_groups"], 1)

    def test_index_is_independent_of_input_order(self):
        rows = [sample("1", "a", "one", "Original text"), sample("2", "b", "two", "Original text"),
                sample("3", "c", "three", "Unrelated content")]
        self.assertEqual(group_documents(rows), group_documents(list(reversed(rows))))

    def test_duplicate_sample_id_is_rejected(self):
        rows = [sample("1", "a", "one", "Original text"), sample("1", "b", "two", "Different content")]
        with self.assertRaisesRegex(ValueError, "Duplicate sample ID"):
            group_documents(rows)


if __name__ == "__main__":
    unittest.main()
