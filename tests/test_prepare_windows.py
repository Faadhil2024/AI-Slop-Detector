import json
import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

from scripts.prepare_windows import (KEYS, clip_text, crossing_counts, load_tokenizer,
                                     prepare_windows, remove_crossings)
from scripts.prepare_wikipedia import file_sha256, fingerprint
from scripts.split_documents import PARTITIONS, write_jsonl


def tiny_tokenizer():
    terms = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "cafe", "play", "##ing", "!", "世界"]
    terms += [str(i) for i in range(30)]
    tokenizer = Tokenizer(models.WordPiece({term: i for i, term in enumerate(terms)}, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True, strip_accents=True, handle_chinese_chars=False)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    return tokenizer


class WindowTests(unittest.TestCase):
    def test_preserves_original_characters_when_short(self):
        result = clip_text("  Café HELLO!  ", tiny_tokenizer(), 8, 2, 3)
        self.assertEqual(result["text"], "  Café HELLO!  ")
        self.assertEqual(result["input_ids"], [2, 6, 5, 9, 3])
        self.assertFalse(result["window_truncated"])

    def test_avoids_cutting_a_wordpiece_word_in_half(self):
        tokenizer = tiny_tokenizer()
        result = clip_text("Hello playing hello", tokenizer, 4, 2, 3)
        self.assertEqual(result["text"], "Hello")
        self.assertEqual(result["input_ids"], [2, 5, 3])
        self.assertTrue(result["window_truncated"])
        result = clip_text("Hello playing hello", tokenizer, 5, 2, 3)
        self.assertEqual(result["text"], "Hello playing")
        self.assertEqual(result["input_ids"], [2, 5, 7, 8, 3])

    def test_unicode_offsets_reproduce_original_prefix(self):
        tokenizer = tiny_tokenizer()
        result = clip_text("Café 世界 hello playing", tokenizer, 4, 2, 3)
        self.assertEqual(result["text"], "Café 世界")
        self.assertEqual(result["input_ids"], tokenizer.encode("Café 世界").ids)

    def test_token_identity_can_collide_for_different_raw_text(self):
        a = clip_text("blorb", tiny_tokenizer(), 8, 2, 3)
        b = clip_text("snorf", tiny_tokenizer(), 8, 2, 3)
        self.assertNotEqual(a["window_fingerprint"], b["window_fingerprint"])
        self.assertEqual(a["input_ids_sha256"], b["input_ids_sha256"])

    def test_empty_normalized_window_is_not_an_example(self):
        self.assertIsNone(clip_text(" \t\n", tiny_tokenizer(), 8, 2, 3))

    def test_collision_filter_protects_evaluation_without_labels(self):
        splits = {p: [] for p in PARTITIONS}
        def row(sid, text_hash, token_hash):
            return {"sample_id": sid, "window_fingerprint": text_hash, "input_ids_sha256": token_hash}
        splits["test"] = [row("t1", "a", "1"), row("t2", "a", "1")]
        splits["threshold"] = [row("h", "b", "2")]
        splits["validation"] = [row("v", "c", "2")]
        splits["train"] = [row("r1", "a", "3"), row("r2", "d", "1"), row("r3", "e", "4")]
        self.assertEqual(crossing_counts(splits), {"window_fingerprint": 1, "input_ids_sha256": 2})
        kept, excluded = remove_crossings(splits)
        self.assertEqual([r["sample_id"] for r in kept["test"]], ["t1", "t2"])
        self.assertEqual([r["sample_id"] for r in kept["train"]], ["r3"])
        self.assertEqual(excluded["train"], 2)
        self.assertEqual(excluded["validation"], 1)
        self.assertEqual(crossing_counts(kept), dict.fromkeys(KEYS, 0))

    def test_verified_split_round_trip_and_determinism(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer_path = root / "tokenizer.json"
            tokenizer = tiny_tokenizer()
            tokenizer.save(str(tokenizer_path))
            config = {"max_length": 4, "vocab_size": tokenizer.get_vocab_size(), "cls_id": 2, "sep_id": 3,
                      "tokenizer_sha256": file_sha256(tokenizer_path)}
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            self.assertIsNotNone(load_tokenizer(tokenizer_path, config))
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_tokenizer(tokenizer_path, {**config, "tokenizer_sha256": "wrong"})
            split_dir = root / "splits"
            split_dir.mkdir()
            hashes = {}
            for index, partition in enumerate(PARTITIONS):
                rows = []
                cases = [(0, "seen", "human"), (1, "seen", "seen")]
                if partition == "test":
                    cases += [(1, "seen", "unseen"), (0, "unseen", "human"), (1, "unseen", "seen"), (1, "unseen", "unseen")]
                for i, (label, domain, status) in enumerate(cases):
                    text = f"{index * 5 + i} hello playing"
                    sid = f"{partition}-{i}"
                    rows.append({"sample_id": sid, "partition": partition, "text": text, "label": label,
                                 "leakage_group_id": sid, "domain_status": domain, "generator_status": status,
                                 "text_fingerprint": fingerprint(text)})
                if partition == "train":
                    rows.append({**rows[0], "sample_id": "collision", "text": "20 hello"})
                hashes[partition] = write_jsonl(split_dir / f"{partition}.jsonl", rows)
            (split_dir / "split.manifest.json").write_text(json.dumps({"output_sha256": hashes,
                "config": {"minimum_threshold_human_groups": 1}}), encoding="utf-8")
            first = prepare_windows(config_path, tokenizer_path, split_dir, root / "windows-a")
            second = prepare_windows(config_path, tokenizer_path, split_dir, root / "windows-b")
            self.assertEqual(first, second)
            self.assertEqual(first["excluded_cross_partition_collisions"]["train"], 1)
            self.assertEqual(first["partitions"]["test"]["records"], 6)
            self.assertEqual(first["crossings_after"], dict.fromkeys(KEYS, 0))
            self.assertEqual(first["input_sha256"], hashes)
            with self.assertRaisesRegex(ValueError, "overwrite"):
                prepare_windows(config_path, tokenizer_path, split_dir, split_dir)
            with (split_dir / "test.jsonl").open("a", encoding="utf-8") as stream:
                stream.write("{}\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                prepare_windows(config_path, tokenizer_path, split_dir, root / "windows-c")


if __name__ == "__main__":
    unittest.main()
