"""Construct and inspect the DistilBERT sequence-classification LoRA adapter."""

from __future__ import annotations


def attach_lora(model, config: dict):
    from peft import LoraConfig, TaskType, get_peft_model

    targets = set(config["target_modules"])
    heads = set(config["modules_to_save"])
    module_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    if targets != {"q_lin", "v_lin"} or heads != {"pre_classifier", "classifier"}:
        raise ValueError("Expected DistilBERT query/value projections and both classification head layers")
    if not (targets | heads) <= module_names:
        raise ValueError("Base model does not expose the required DistilBERT modules")
    if config["rank"] < 1 or config["alpha"] < 1 or not 0 <= config["dropout"] < 1:
        raise ValueError("Invalid LoRA rank, scaling or dropout")
    adapter = LoraConfig(task_type=TaskType.SEQ_CLS, r=config["rank"], lora_alpha=config["alpha"],
                         lora_dropout=config["dropout"], target_modules=sorted(targets),
                         modules_to_save=sorted(heads), bias="none")
    tuned = get_peft_model(model, adapter)
    inspect_trainable_parameters(tuned, config)
    return tuned


def inspect_trainable_parameters(model, config: dict) -> dict:
    lora_count = head_count = frozen_count = 0
    found_targets, found_heads = set(), set()
    for name, parameter in model.named_parameters():
        n = parameter.numel()
        if not parameter.requires_grad:
            frozen_count += n
            continue
        if ".lora_A." in name or ".lora_B." in name:
            matches = [module for module in config["target_modules"] if f".{module}." in name]
            if len(matches) != 1:
                raise ValueError(f"Unexpected LoRA trainable parameter: {name}")
            found_targets.update(matches)
            lora_count += n
        elif ".modules_to_save." in name:
            matches = [module for module in config["modules_to_save"] if f".{module}.modules_to_save." in name]
            if len(matches) != 1:
                raise ValueError(f"Unexpected trainable head parameter: {name}")
            found_heads.update(matches)
            head_count += n
        else:
            raise ValueError(f"Unintended trainable base parameter: {name}")
    if found_targets != set(config["target_modules"]) or found_heads != set(config["modules_to_save"]):
        raise ValueError("Not all requested LoRA projections and classification head layers are trainable")
    trainable = lora_count + head_count
    total = trainable + frozen_count
    if not 0 < trainable < total:
        raise ValueError("Expected a nonempty trainable adapter and a frozen base")
    return {"lora_parameters": lora_count, "classification_head_parameters": head_count,
            "trainable_parameters": trainable, "frozen_parameters": frozen_count,
            "total_parameters": total, "trainable_parameter_fraction": trainable / total}
