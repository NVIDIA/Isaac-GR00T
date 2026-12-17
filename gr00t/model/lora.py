# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LoRA fine-tuning that saves plain, deployable checkpoints.

Adapters are injected in place with PEFT (the model keeps its own class), trained, and
folded back into the base weights whenever a checkpoint is written. A saved checkpoint
therefore has exactly the keys of the model without LoRA and loads with
``Gr00tPolicy`` / ``AutoModel.from_pretrained`` and the deployment exporters unchanged.
The unmerged adapter weights are saved next to it in :data:`LORA_ADAPTERS_FILENAME`, so
a run can resume from the checkpoint with its adapters intact.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import logging
from pathlib import Path
import weakref

from peft import LoraConfig, inject_adapter_in_model
from peft.tuners.lora import LoraLayer
import safetensors.torch
import torch
from torch import nn


logger = logging.getLogger(__name__)

ADAPTER_NAME = "default"
LORA_ADAPTERS_FILENAME = "lora_adapters.safetensors"
_SAFE_WEIGHTS_NAME = "model.safetensors"
_SAFE_WEIGHTS_INDEX_NAME = "model.safetensors.index.json"


def linear_layer_names(model: nn.Module, prefixes: Sequence[str]) -> list[str]:
    """Names of the ``nn.Linear`` modules of ``model`` inside any of ``prefixes``."""
    modules = dict(model.named_modules())
    missing = [prefix for prefix in prefixes if prefix not in modules]
    if missing:
        raise ValueError(f"LoRA target modules not found in the model: {missing}")
    return [
        name
        for name, module in modules.items()
        if isinstance(module, nn.Linear)
        and any(name.startswith(f"{prefix}.") for prefix in prefixes)
    ]


def apply_lora(
    model: nn.Module,
    prefixes: Sequence[str],
    rank: int,
    alpha: int,
    dropout: float,
) -> list[str]:
    """Inject LoRA adapters into every ``nn.Linear`` under ``prefixes``, in place.

    The adapted layers train only through their adapters (their base weight and bias are
    frozen); every other parameter keeps the ``requires_grad`` it had, so the model's
    ``tune_*`` settings still decide what else trains.

    Returns the names of the adapted layers.
    """
    if rank <= 0:
        raise ValueError(f"LoRA rank must be positive, got {rank}")
    targets = linear_layer_names(model, prefixes)
    if not targets:
        raise ValueError(f"No nn.Linear layers to adapt under {list(prefixes)}")

    trainable = {id(p): p.requires_grad for p in model.parameters()}
    # PEFT freezes every parameter that is not an adapter; restore the rest below.
    inject_adapter_in_model(
        LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=targets),
        model,
        adapter_name=ADAPTER_NAME,
    )
    layers = lora_layers(model)
    adapted_base = {id(p) for layer in layers.values() for p in layer.base_layer.parameters()}
    for name, param in model.named_parameters():
        if ".lora_" in name:
            param.requires_grad = True
        elif id(param) in adapted_base:
            param.requires_grad = False
        else:
            param.requires_grad = trainable[id(param)]

    _keep_adapter_dropout_in_train_mode(model, layers.values())

    adapter_params = sum(p.numel() for n, p in model.named_parameters() if ".lora_" in n)
    logger.info(
        "LoRA: adapted %d linear layers under %s (rank=%d, alpha=%d, dropout=%s), "
        "%s adapter parameters",
        len(targets),
        list(prefixes),
        rank,
        alpha,
        dropout,
        f"{adapter_params:,}",
    )
    return targets


def _keep_adapter_dropout_in_train_mode(model: nn.Module, layers) -> None:
    """Follow the model's train/eval mode in the adapters' dropout.

    The backbone and action head put their frozen parts in eval mode at every forward
    (``set_frozen_modules_to_eval_mode``), which would switch off the dropout of adapters
    living there. The adapters are trained, so their dropout follows the whole model.
    """
    root = weakref.ref(model)

    def follow_root_mode(layer: LoraLayer, _args) -> None:
        owner = root()
        if owner is not None:
            layer.lora_dropout.train(owner.training)

    for layer in layers:
        layer.register_forward_pre_hook(follow_root_mode)


def lora_layers(model: nn.Module) -> dict[str, LoraLayer]:
    """The LoRA-adapted layers of ``model``, by module name."""
    return {name: m for name, m in model.named_modules() if isinstance(m, LoraLayer)}


def has_lora(model: nn.Module) -> bool:
    return any(isinstance(m, LoraLayer) for m in model.modules())


def _delta_weight(
    layer: LoraLayer, lora_a: torch.Tensor, lora_b: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    delta = (lora_b.float() @ lora_a.float()) * layer.scaling[ADAPTER_NAME]
    return delta.to(dtype)


def merged_state_dict(
    model: nn.Module, state_dict: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Fold the adapters of a LoRA ``state_dict`` into the base weights.

    The result has the keys of the model without LoRA, so it loads into a plain model.
    ``state_dict`` is not modified.
    """
    merged = dict(state_dict)
    for name, layer in lora_layers(model).items():
        weight = merged.pop(f"{name}.base_layer.weight")
        lora_a = merged.pop(f"{name}.lora_A.{ADAPTER_NAME}.weight")
        lora_b = merged.pop(f"{name}.lora_B.{ADAPTER_NAME}.weight")
        merged[f"{name}.weight"] = weight + _delta_weight(layer, lora_a, lora_b, weight.dtype)
        bias = merged.pop(f"{name}.base_layer.bias", None)
        if bias is not None:
            merged[f"{name}.bias"] = bias
    return merged


def adapter_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The adapter tensors of a LoRA ``state_dict``."""
    return {k: v for k, v in state_dict.items() if ".lora_" in k}


def save_lora_adapters(
    state_dict: dict[str, torch.Tensor], output_dir: str | Path, config: dict
) -> None:
    """Write the adapter tensors of ``state_dict`` next to a merged checkpoint."""
    adapters = {k: v.detach().contiguous().cpu() for k, v in adapter_state_dict(state_dict).items()}
    safetensors.torch.save_file(
        adapters,
        str(Path(output_dir) / LORA_ADAPTERS_FILENAME),
        metadata={"format": "pt", "lora_config": json.dumps(config)},
    )


def lora_config_of(model: nn.Module) -> dict:
    """Rank, alpha and adapted layers of ``model``, recorded with saved adapters."""
    layers = lora_layers(model)
    first = next(iter(layers.values()))
    return {
        "rank": first.r[ADAPTER_NAME],
        "alpha": first.lora_alpha[ADAPTER_NAME],
        "target_modules": sorted(layers),
    }


def _read_merged_checkpoint(checkpoint_dir: Path) -> dict[str, torch.Tensor]:
    single = checkpoint_dir / _SAFE_WEIGHTS_NAME
    if single.is_file():
        return safetensors.torch.load_file(str(single), device="cpu")
    index = checkpoint_dir / _SAFE_WEIGHTS_INDEX_NAME
    if index.is_file():
        state_dict: dict[str, torch.Tensor] = {}
        for shard in sorted(set(json.loads(index.read_text())["weight_map"].values())):
            state_dict.update(safetensors.torch.load_file(str(checkpoint_dir / shard), "cpu"))
        return state_dict
    raise ValueError(
        f"No safetensors weights in {checkpoint_dir}: a LoRA run resumes only from "
        f"checkpoints it saved itself"
    )


def load_lora_checkpoint(model: nn.Module, checkpoint_dir: str | Path) -> None:
    """Restore a LoRA ``model`` from a checkpoint written by a LoRA run.

    Every trained parameter comes from the checkpoint: adapters from
    :data:`LORA_ADAPTERS_FILENAME`, everything else from the merged weights. The adapted
    layers' frozen base weights are kept as they are in ``model`` (the base checkpoint the
    run started from), so resuming does not round the merged weights back apart.
    """
    checkpoint_dir = Path(checkpoint_dir)
    adapters_file = checkpoint_dir / LORA_ADAPTERS_FILENAME
    if not adapters_file.is_file():
        raise ValueError(
            f"{checkpoint_dir} has no {LORA_ADAPTERS_FILENAME}: it was not saved by a LoRA "
            f"run, so a LoRA run cannot resume from it"
        )
    state_dict = _read_merged_checkpoint(checkpoint_dir)
    kept_base_weights = set()
    for name in lora_layers(model):
        state_dict.pop(f"{name}.weight", None)
        bias = state_dict.pop(f"{name}.bias", None)
        if bias is not None:
            state_dict[f"{name}.base_layer.bias"] = bias
        kept_base_weights.add(f"{name}.base_layer.weight")
    state_dict.update(safetensors.torch.load_file(str(adapters_file), device="cpu"))

    result = model.load_state_dict(state_dict, strict=False)
    missing = set(result.missing_keys) - kept_base_weights
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"LoRA checkpoint {checkpoint_dir} does not match the model: "
            f"missing {sorted(missing)}, unexpected {sorted(result.unexpected_keys)}"
        )
