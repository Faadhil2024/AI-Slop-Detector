"""Exercise merged LoRA, dynamic ONNX export and CPU runtime on a tiny synthetic model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.export_onnx import check_parity, export_logits, make_ort_session, pytorch_logits, save_json
from scripts.lora_model import attach_lora
from scripts.score_development import read_json
from scripts.train_baseline import peak_process_memory


def tiny_export(output: Path, config: dict) -> dict:
    import onnx
    import torch
    from transformers import DistilBertConfig, DistilBertForSequenceClassification

    torch.manual_seed(42)
    torch.set_num_threads(config["runtime"]["intra_op_threads"])
    base = DistilBertForSequenceClassification(DistilBertConfig(vocab_size=100, n_layers=2, n_heads=4, dim=32,
                                                               hidden_dim=64, max_position_embeddings=32, num_labels=2,
                                                               dropout=0., attention_dropout=0., seq_classif_dropout=0.))
    model = attach_lora(base, {"rank": 2, "alpha": 4, "dropout": 0., "target_modules": ["q_lin", "v_lin"],
                             "modules_to_save": ["pre_classifier", "classifier"]}).eval()
    # Nonzero adapter updates ensure a no-op merge would be caught by parity.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_B." in name:
                parameter.normal_(std=.05)
    batches = {
        "trace_batch": {"input_ids": np.array([[1, 12, 13, 2, 0, 0, 0, 0], [1, 21, 22, 23, 24, 25, 26, 2]], dtype=np.int64),
                        "attention_mask": np.array([[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=np.int64)},
        "short_single": {"input_ids": np.array([[1, 12, 2, 0]], dtype=np.int64),
                         "attention_mask": np.array([[1, 1, 1, 0]], dtype=np.int64)},
        "long_single": {"input_ids": np.array([[1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 2]], dtype=np.int64),
                        "attention_mask": np.ones((1, 12), dtype=np.int64)}}
    frozen = {"calibration": {"slope": .75, "intercept": .1}, "cutoffs": {"binary_generated_margin_cutoff": 1.,
              "human_margin_cutoff": -1., "generated_margin_cutoff": 1.}}
    references = {name: pytorch_logits(model, inputs) for name, inputs in batches.items()}
    merged = model.merge_and_unload(safe_merge=True).eval()
    merge = {name: check_parity(references[name], pytorch_logits(merged, inputs), frozen, config) for name, inputs in batches.items()}
    output.mkdir(parents=True, exist_ok=False)
    path = output / "tiny.onnx"
    export_logits(merged, batches["trace_batch"], path, config)
    onnx.checker.check_model(str(path))
    session = make_ort_session(path, config["runtime"])
    parity = {name: check_parity(references[name], session.run(["logits"], inputs)[0], frozen, config) for name, inputs in batches.items()}
    report = {"schema_version": 1, "model": "synthetic_tiny_distilbert_with_nonzero_lora", "onnx_bytes": path.stat().st_size,
              "batch_shapes": {name: list(inputs["input_ids"].shape) for name, inputs in batches.items()},
              "merge_parity": merge, "onnx_parity": parity, "process_memory": peak_process_memory(),
              "note": "Synthetic export/inference correctness only. Not a real trained E4 export or detector quality result."}
    save_json(output / "smoke_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/deployment/smoke"))
    args = parser.parse_args()
    report = tiny_export(args.output_dir, read_json(Path("configs/onnx_export.json")))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
