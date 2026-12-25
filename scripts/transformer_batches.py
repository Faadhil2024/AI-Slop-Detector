"""Build deterministic, dynamically padded batches from the audited text windows."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

import torch


@dataclass
class TextBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    sample_ids: list[str]

    def model_inputs(self, device: torch.device | str) -> dict[str, torch.Tensor]:
        # Sample identifiers are for matching predictions to records, never model features.
        return {"input_ids": self.input_ids.to(device), "attention_mask": self.attention_mask.to(device),
                "labels": self.labels.to(device)}


def padded_length(length: int, max_length: int, multiple: int) -> int:
    if not 0 < length <= max_length or multiple < 1:
        raise ValueError("Invalid sequence length or padding multiple")
    return min(max_length, ((length + multiple - 1) // multiple) * multiple)


def collate_windows(rows: list[dict], pad_id: int, max_length: int, multiple: int) -> TextBatch:
    if not rows:
        raise ValueError("Cannot collate an empty batch")
    lengths = [len(row["input_ids"]) for row in rows]
    if any(length < 1 or length > max_length for length in lengths):
        raise ValueError("Sequence exceeds the shared input-window bounds")
    width = padded_length(max(lengths), max_length, multiple)
    input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    masks = torch.zeros((len(rows), width), dtype=torch.long)
    for i, row in enumerate(rows):
        n = lengths[i]
        input_ids[i, :n] = torch.tensor(row["input_ids"], dtype=torch.long)
        # Build masks from original lengths: a literal [PAD] token in text isn't added padding.
        masks[i, :n] = 1
    labels = [row["label"] for row in rows]
    if any(type(label) is not int or label not in (0, 1) for label in labels):
        raise ValueError("Expected binary integer labels")
    return TextBatch(input_ids, masks, torch.tensor(labels, dtype=torch.long), [row["sample_id"] for row in rows])


def make_index_batches(lengths: list[int], batch_size: int, *, seed: int | None = None,
                       epoch: int = 0, bucket_multiplier: int | None = None) -> list[list[int]]:
    if batch_size < 1 or not lengths or any(n < 1 for n in lengths):
        raise ValueError("A positive batch size and nonempty sequences are required")
    if bucket_multiplier is not None and (bucket_multiplier < 1 or seed is None):
        raise ValueError("Length bucketing requires a seed and positive multiplier")
    indices = list(range(len(lengths)))
    if seed is None:
        return [indices[i:i + batch_size] for i in range(0, len(indices), batch_size)]
    rng = random.Random(f"{seed}:{epoch}")
    rng.shuffle(indices)
    if bucket_multiplier is None:
        return [indices[i:i + batch_size] for i in range(0, len(indices), batch_size)]
    # Sort only shuffled pools, then shuffle micro-batches. Nearby lengths reduce padding waste.
    pool_size = batch_size * bucket_multiplier
    batches = []
    for start in range(0, len(indices), pool_size):
        pool = sorted(indices[start:start + pool_size], key=lengths.__getitem__)
        batches.extend(pool[i:i + batch_size] for i in range(0, len(pool), batch_size))
    rng.shuffle(batches)
    return batches


def accumulation_groups(batches: list[list[int]], micro_batches_per_step: int) -> list[list[list[int]]]:
    if micro_batches_per_step < 1 or not batches or any(not batch for batch in batches):
        raise ValueError("Expected nonempty micro-batches and a positive accumulation count")
    return [batches[i:i + micro_batches_per_step] for i in range(0, len(batches), micro_batches_per_step)]


def accumulation_weights(group: list[list[int]]) -> list[float]:
    """Weights for averaging mean micro-batch losses over all examples in one optimizer step."""
    if not group or any(not batch for batch in group):
        raise ValueError("An optimizer step must contain nonempty micro-batches")
    total = sum(len(batch) for batch in group)
    return [len(batch) / total for batch in group]


def schedule_fingerprint(rows: list[dict], batches: list[list[int]]) -> str:
    ids = [[rows[i]["sample_id"] for i in batch] for batch in batches]
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()


def audit_schedule(rows: list[dict], batches: list[list[int]], *, pad_id: int, max_length: int, multiple: int) -> dict:
    if sorted(i for batch in batches for i in batch) != list(range(len(rows))):
        raise ValueError("Batch schedule must visit every sample exactly once")
    tokens = slots = max_width = 0
    for indices in batches:
        group = [rows[i] for i in indices]
        batch = collate_windows(group, pad_id, max_length, multiple)
        for i, row in enumerate(group):
            n = len(row["input_ids"])
            if (batch.input_ids[i, :n].tolist() != row["input_ids"] or
                    batch.attention_mask[i, :n].tolist() != [1] * n or
                    batch.attention_mask[i, n:].any() or
                    (batch.input_ids[i, n:] != pad_id).any()):
                raise ValueError("Collation changed original tokens or produced invalid padding")
        tokens += int(batch.attention_mask.sum().item())
        slots += batch.input_ids.numel()
        max_width = max(max_width, batch.input_ids.shape[1])
    return {"records": len(rows), "micro_batches": len(batches), "max_padded_length": max_width,
            "unmasked_token_count": tokens, "allocated_token_slots": slots, "padding_tokens": slots - tokens,
            "token_slot_utilization": tokens / slots, "schedule_sha256": schedule_fingerprint(rows, batches)}
