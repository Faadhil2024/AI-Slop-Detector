import unittest

import torch

from scripts.transformer_batches import (accumulation_groups, accumulation_weights, audit_schedule,
                                         collate_windows, make_index_batches, padded_length, schedule_fingerprint)


def rows_for_lengths(lengths):
    return [{"sample_id": f"item-{i}", "input_ids": [101] + [1000 + i] * (n - 2) + [102],
             "label": i % 2} for i, n in enumerate(lengths)]


class TransformerBatchesTests(unittest.TestCase):
    def test_dynamic_padding_preserves_token_ids_and_masks(self):
        rows = [{"sample_id": "human", "input_ids": [101, 0, 102], "label": 0},
                {"sample_id": "generated", "input_ids": [101, 12, 13, 14, 102], "label": 1}]
        batch = collate_windows(rows, 0, 128, 8)
        self.assertEqual(batch.input_ids.shape, (2, 8))
        self.assertEqual(batch.input_ids[0].tolist(), [101, 0, 102, 0, 0, 0, 0, 0])
        self.assertEqual(batch.attention_mask[0].tolist(), [1, 1, 1, 0, 0, 0, 0, 0])
        self.assertEqual(batch.attention_mask[1].tolist(), [1, 1, 1, 1, 1, 0, 0, 0])
        self.assertEqual(batch.labels.tolist(), [0, 1])
        self.assertEqual(batch.sample_ids, ["human", "generated"])
        self.assertEqual(set(batch.model_inputs("cpu")), {"input_ids", "attention_mask", "labels"})
        self.assertEqual(batch.input_ids.dtype, torch.long)

    def test_padding_bounds_and_empty_batch_checks(self):
        self.assertEqual(padded_length(125, 128, 8), 128)
        self.assertEqual(padded_length(127, 127, 8), 127)
        with self.assertRaises(ValueError):
            collate_windows([], 0, 128, 8)
        with self.assertRaises(ValueError):
            collate_windows(rows_for_lengths([129]), 0, 128, 8)

    def test_seeded_schedule_covers_every_example_and_changes_across_epochs(self):
        lengths = [5 + i % 80 for i in range(101)]
        first = make_index_batches(lengths, 4, seed=42, bucket_multiplier=8)
        repeated = make_index_batches(lengths, 4, seed=42, bucket_multiplier=8)
        second = make_index_batches(lengths, 4, seed=42, epoch=1, bucket_multiplier=8)
        self.assertEqual(first, repeated)
        self.assertNotEqual(first, second)
        self.assertEqual(sorted(i for group in first for i in group), list(range(len(lengths))))
        self.assertEqual(sorted(i for group in second for i in group), list(range(len(lengths))))
        self.assertTrue(all(1 <= len(group) <= 4 for group in first))
        self.assertEqual(schedule_fingerprint(rows_for_lengths(lengths), first), schedule_fingerprint(rows_for_lengths(lengths), repeated))

    def test_validation_order_is_not_reshuffled(self):
        self.assertEqual(make_index_batches([3, 8, 4, 7, 6], 2), [[0, 1], [2, 3], [4]])

    def test_bucketed_schedule_reduces_padding_for_varied_lengths(self):
        lengths = [4, 16, 32, 80, 128] * 16
        rows = rows_for_lengths(lengths)
        plain = make_index_batches(lengths, 4, seed=42)
        bucketed = make_index_batches(lengths, 4, seed=42, bucket_multiplier=32)
        args = {"pad_id": 0, "max_length": 128, "multiple": 8}
        a, b = audit_schedule(rows, plain, **args), audit_schedule(rows, bucketed, **args)
        self.assertEqual(a["unmasked_token_count"], b["unmasked_token_count"])
        self.assertLess(b["allocated_token_slots"], a["allocated_token_slots"])
        with self.assertRaisesRegex(ValueError, "exactly once"):
            audit_schedule(rows, [[0, 0]], **args)

    def test_tail_accumulation_weights_match_full_sample_mean_gradient(self):
        # A final, shorter micro-batch must get the right weight rather than the same weight as a full one.
        batches = [[0, 1], [2, 3], [4]]
        groups = accumulation_groups(batches, 2)
        self.assertEqual(groups, [[[0, 1], [2, 3]], [[4]]])
        self.assertEqual(accumulation_weights(groups[-1]), [1.0])
        group = [[0, 1], [2]]
        values = torch.tensor([1.0, 2.0, 4.0])
        reference = torch.tensor(0.5, requires_grad=True)
        ((reference * values).square().mean()).backward()
        accumulated = torch.tensor(0.5, requires_grad=True)
        for batch, weight in zip(group, accumulation_weights(group), strict=True):
            (weight * (accumulated * values[batch]).square().mean()).backward()
        torch.testing.assert_close(accumulated.grad, reference.grad)


if __name__ == "__main__":
    unittest.main()
