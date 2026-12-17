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

"""LoRA fine-tuning on CPU with a tiny Gr00tN1d7 (real Qwen3-VL backbone, random weights).

Covers what makes LoRA usable end to end: which parameters train, adapter dropout under
the frozen-module eval switch, checkpoints saved by ``Gr00tTrainer`` loading into a plain
``Gr00tN1d7`` with identical outputs, and resuming a LoRA run from its checkpoint.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.experiment.trainer import Gr00tTrainer
from gr00t.model.gr00t_n1d7.setup import LORA_TARGET_MODULES, apply_lora_from_config
from gr00t.model.lora import (
    LORA_ADAPTERS_FILENAME,
    apply_lora,
    load_lora_checkpoint,
    lora_layers,
    merged_state_dict,
)
import pytest
import safetensors.torch
import torch
from torch.utils.data import Dataset
from transformers import TrainerCallback, TrainingArguments


qwen3_vl = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration  # noqa: E402


IMAGE_TOKEN_ID = 60
TEXT_HIDDEN = 32
SEQ_LEN = 10
PATCHES_PER_IMAGE = 16  # grid (1, 4, 4); 4 image tokens after the 2x2 spatial merge


def _tiny_qwen3_vl(*_args, **_kwargs) -> Qwen3VLForConditionalGeneration:
    config = Qwen3VLConfig(
        text_config=dict(
            vocab_size=64,
            hidden_size=TEXT_HIDDEN,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3]},
        ),
        vision_config=dict(
            depth=1,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=TEXT_HIDDEN,
            num_position_embeddings=16,
            deepstack_visual_indexes=[0],
        ),
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
    )
    return Qwen3VLForConditionalGeneration(config)


def _config(**overrides) -> Gr00tN1d7Config:
    values = dict(
        model_name="nvidia/Cosmos-Reason2-2B",
        backbone_embedding_dim=TEXT_HIDDEN,
        select_layer=2,
        use_flash_attention=False,
        load_bf16=False,
        backbone_trainable_params_fp32=False,
        hidden_size=64,
        input_embedding_dim=64,
        max_state_dim=7,
        max_action_dim=7,
        action_horizon=4,
        max_num_embodiments=4,
        max_seq_len=32,
        use_alternate_vl_dit=False,
        state_dropout_prob=0.0,
        attn_dropout=0.0,
        diffusion_model_cfg={
            "positional_embeddings": None,
            "num_layers": 2,
            "num_attention_heads": 2,
            "attention_head_dim": 32,
            "norm_type": "ada_norm",
            "dropout": 0.0,
            "final_dropout": False,
            "output_dim": 64,
            "interleave_self_attention": True,
        },
    )
    values.update(overrides)
    return Gr00tN1d7Config(**values)


@pytest.fixture
def tiny_backbone():
    """Build every Gr00tN1d7 in the test with the tiny Qwen3-VL instead of the 2B one."""
    with (
        patch(
            "gr00t.model.modules.qwen3_backbone.Qwen3VLForConditionalGeneration.from_pretrained",
            side_effect=_tiny_qwen3_vl,
        ),
        patch("gr00t.model.gr00t_n1d7.processing_gr00t_n1d7.build_processor"),
    ):
        yield


def _model(**overrides):
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7

    torch.manual_seed(0)
    return Gr00tN1d7(_config(**overrides))


def _lora_settings(targets=("action_head", "llm", "visual"), rank=4):
    return SimpleNamespace(
        lora_rank=rank, lora_alpha=8, lora_dropout=0.0, lora_targets=list(targets)
    )


def _sample(seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(0, 50, (SEQ_LEN,), generator=g)
    input_ids[2:6] = IMAGE_TOKEN_ID
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones(SEQ_LEN, dtype=torch.long),
        "pixel_values": torch.randn(PATCHES_PER_IMAGE, 24, generator=g),
        "image_grid_thw": torch.tensor([1, 4, 4]),
        "state": torch.randn(1, 7, generator=g),
        "action": torch.randn(4, 7, generator=g),
        "action_mask": torch.ones(4, 7),
        "embodiment_id": torch.tensor(0),
    }


def _collate(samples: list[dict]) -> dict:
    batch = {k: torch.stack([s[k] for s in samples]) for k in samples[0]}
    batch["pixel_values"] = torch.cat([s["pixel_values"] for s in samples])
    return {"inputs": batch}


class _Samples(Dataset):
    seed = 0

    def __len__(self) -> int:
        return 8

    def __getitem__(self, i: int) -> dict:
        return _sample(i)

    def reset_seed(self, seed: int) -> None:
        self.seed = seed


def _loss(model, seed: int = 0) -> torch.Tensor:
    model.eval()
    torch.manual_seed(seed)
    with torch.no_grad():
        return model(_collate([_sample(0), _sample(1)])["inputs"])["loss"]


def _randomize_adapters(model) -> None:
    # lora_B starts at zero, which would make merging trivially correct.
    torch.manual_seed(1)
    for layer in lora_layers(model).values():
        torch.nn.init.normal_(layer.lora_B["default"].weight, std=0.5)


def test_targets_name_existing_modules(tiny_backbone):
    modules = dict(_model().named_modules())
    for prefix in LORA_TARGET_MODULES.values():
        assert prefix in modules


def test_only_adapters_and_untargeted_tuned_params_train(tiny_backbone):
    model = _model(tune_llm=False, tune_visual=False)
    trainable_before = {n for n, p in model.named_parameters() if p.requires_grad}

    targets = apply_lora(model, ["action_head.model"], rank=4, alpha=8, dropout=0.0)

    assert targets and all(t.startswith("action_head.model.") for t in targets)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    adapters = {n for n in trainable if ".lora_" in n}
    assert len(adapters) == 2 * len(targets)
    for name in targets:
        assert f"{name}.base_layer.weight" not in trainable
    # Untargeted parameters keep what the tune_* flags decided.
    assert trainable - adapters == {
        n for n in trainable_before if not any(n.startswith(f"{t}.") for t in targets)
    }
    assert not any(n.startswith("backbone.model.model.") for n in trainable)


def test_apply_lora_from_config(tiny_backbone):
    model = _model()
    apply_lora_from_config(model, _lora_settings(rank=0))
    assert not lora_layers(model)

    with pytest.raises(ValueError, match="lora_targets"):
        apply_lora_from_config(model, _lora_settings(targets=["vision"]))

    apply_lora_from_config(model, _lora_settings())
    adapted = lora_layers(model)
    for prefix in LORA_TARGET_MODULES.values():
        assert any(name.startswith(f"{prefix}.") for name in adapted)


def test_adapter_dropout_follows_the_model_mode(tiny_backbone):
    model = _model(tune_llm=False)
    apply_lora(model, [LORA_TARGET_MODULES["llm"]], rank=4, alpha=8, dropout=0.5)
    dropouts = [layer.lora_dropout["default"] for layer in lora_layers(model).values()]

    model.train()
    model(_collate([_sample(0)])["inputs"])
    # The frozen language model is switched to eval inside forward; its adapters are not.
    assert not model.backbone.model.model.language_model.training
    assert all(d.training for d in dropouts)

    model.eval()
    with torch.no_grad():
        model(_collate([_sample(0)])["inputs"])
    assert not any(d.training for d in dropouts)


def test_merged_state_dict_loads_into_a_plain_model_with_the_same_outputs(tiny_backbone):
    model = _model()
    apply_lora_from_config(model, _lora_settings())
    _randomize_adapters(model)

    plain = _model()
    plain.load_state_dict(merged_state_dict(model, model.state_dict()), strict=True)

    torch.testing.assert_close(_loss(plain), _loss(model), rtol=1e-5, atol=1e-6)
    assert not torch.allclose(_loss(plain), _loss(_model()))


class _KeepStateAtSave(TrainerCallback):
    def __init__(self, model):
        self.model = model
        self.states = {}

    def on_save(self, args, state, control, **kwargs):
        self.states[state.global_step] = {
            k: v.detach().clone() for k, v in self.model.state_dict().items()
        }


def _trainer(model, output_dir: Path, max_steps: int) -> Gr00tTrainer:
    args = TrainingArguments(
        output_dir=str(output_dir),
        max_steps=max_steps,
        per_device_train_batch_size=2,
        learning_rate=1e-2,
        save_steps=1,
        logging_steps=1,
        report_to="none",
        use_cpu=True,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        ignore_data_skip=True,
    )
    return Gr00tTrainer(model=model, args=args, train_dataset=_Samples(), data_collator=_collate)


def test_trainer_checkpoints_deploy_as_plain_models_and_resume(
    tiny_backbone, load_hf_model_weights, tmp_path
):
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7

    model = _model()
    apply_lora_from_config(model, _lora_settings())
    base_weights = {
        name: layer.base_layer.weight.detach().clone() for name, layer in lora_layers(model).items()
    }
    trainer = _trainer(model, tmp_path, max_steps=2)
    kept = _KeepStateAtSave(model)
    trainer.add_callback(kept)
    trainer.train()

    # Each checkpoint holds the merged weights and loads as a plain model, the way
    # Gr00tPolicy loads it, with the outputs of the LoRA model it was saved from.
    checkpoint = tmp_path / "checkpoint-2"
    with load_hf_model_weights():
        plain, info = Gr00tN1d7.from_pretrained(checkpoint, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    saved_keys = set(safetensors.torch.load_file(checkpoint / "model.safetensors"))
    assert saved_keys == set(_model().state_dict())
    torch.testing.assert_close(_loss(plain), _loss(model), rtol=1e-5, atol=1e-6)
    adapters = safetensors.torch.load_file(checkpoint / LORA_ADAPTERS_FILENAME)
    assert adapters and all(".lora_" in k for k in adapters)

    # Resuming restores exactly the state the run had when it saved checkpoint-1.
    resumed = _model()
    apply_lora_from_config(resumed, _lora_settings())
    load_lora_checkpoint(resumed, tmp_path / "checkpoint-1")
    for key, value in kept.states[1].items():
        torch.testing.assert_close(resumed.state_dict()[key], value, rtol=0, atol=0)

    # And HF's resume path goes through it: training continues to step 2 from there,
    # with the adapted layers' base weights still those of the base model.
    resumed = _model()
    apply_lora_from_config(resumed, _lora_settings())
    resume_dir = tmp_path / "resume"
    resume_dir.mkdir()
    _trainer(resumed, resume_dir, max_steps=2).train(
        resume_from_checkpoint=str(tmp_path / "checkpoint-1")
    )
    assert (resume_dir / "checkpoint-2" / LORA_ADAPTERS_FILENAME).is_file()
    for name, layer in lora_layers(resumed).items():
        torch.testing.assert_close(layer.base_layer.weight, base_weights[name], rtol=0, atol=0)


def test_resume_refuses_a_checkpoint_without_adapters(tiny_backbone, tmp_path):
    model = _model()
    model.save_pretrained(tmp_path)
    apply_lora_from_config(model, _lora_settings())
    with pytest.raises(ValueError, match=LORA_ADAPTERS_FILENAME):
        load_lora_checkpoint(model, tmp_path)
