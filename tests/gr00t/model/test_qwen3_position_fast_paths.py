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

"""Parity tests for the Qwen3-VL position fast paths in ``Qwen3Backbone``.

The backbone swaps the vision tower and the VL model onto subclasses that build
the vision position tables once per image grid and the M-RoPE ids on the host.
These tests hold the fast paths to the stock transformers methods with
``torch.equal`` (not ``allclose``): the change is meant to skip repeated work, not
to alter a single value. Tiny randomly initialised models, no checkpoint download.
"""

import copy
import types

import pytest
import torch


qwen3_vl = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
from gr00t.model.modules import qwen3_backbone  # noqa: E402
from gr00t.model.modules.qwen3_backbone import (  # noqa: E402
    Qwen3Backbone,
    _Qwen3VLModelHostRopeIndex,
    _Qwen3VLVisionModelCachedPositions,
)
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig, Qwen3VLVisionConfig  # noqa: E402


Qwen3VLVisionModel = qwen3_vl.Qwen3VLVisionModel
Qwen3VLModel = qwen3_vl.Qwen3VLModel

# One camera resolution repeated (the fine-tuning case), then mixed sizes, a
# multi-frame grid and a repeat that must come back from the cache in batch order.
_SAME_GRIDS = [[1, 8, 8]] * 6
_MIXED_GRIDS = [[1, 8, 8], [1, 4, 12], [2, 6, 6], [1, 8, 8], [1, 12, 4]]


def _vision_config() -> Qwen3VLVisionConfig:
    return Qwen3VLVisionConfig(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        out_hidden_size=16,
        num_position_embeddings=36,
        deepstack_visual_indexes=[0],
    )


def _vision_pair() -> tuple[torch.nn.Module, torch.nn.Module]:
    """A stock vision tower and a fast-path copy holding the same weights."""
    torch.manual_seed(0)
    stock = Qwen3VLVisionModel._from_config(_vision_config()).eval().requires_grad_(False)
    fast = copy.deepcopy(stock)
    fast.__class__ = _Qwen3VLVisionModelCachedPositions
    return stock, fast


def _count_stock_calls(monkeypatch, name: str) -> list[int]:
    """Count how many times the stock (parent) position builder actually runs."""
    calls = [0]
    stock_method = getattr(Qwen3VLVisionModel, name)

    def counted(self, grid_thw):
        calls[0] += 1
        return stock_method(self, grid_thw)

    monkeypatch.setattr(Qwen3VLVisionModel, name, counted)
    return calls


@pytest.mark.parametrize("name", ["fast_pos_embed_interpolate", "rot_pos_emb"])
@pytest.mark.parametrize("grids", [_SAME_GRIDS, _MIXED_GRIDS], ids=["same", "mixed"])
def test_position_tables_match_stock(name, grids):
    stock, fast = _vision_pair()
    grid_thw = torch.tensor(grids)

    expected = getattr(stock, name)(grid_thw)
    first = getattr(fast, name)(grid_thw)
    second = getattr(fast, name)(grid_thw)  # served from the cache

    assert first.dtype == expected.dtype
    assert torch.equal(first, expected)
    assert torch.equal(second, expected)


def test_vision_forward_matches_stock():
    stock, fast = _vision_pair()
    config = stock.config
    grid_thw = torch.tensor(_MIXED_GRIDS)
    patches = int(grid_thw.prod(dim=1).sum())
    patch_dim = config.in_channels * config.temporal_patch_size * config.patch_size**2
    pixel_values = torch.randn(patches, patch_dim)

    with torch.no_grad():
        expected, expected_deepstack = stock(pixel_values, grid_thw=grid_thw)
        for _ in range(2):  # cold cache, then warm cache
            actual, actual_deepstack = fast(pixel_values, grid_thw=grid_thw)
            assert torch.equal(actual, expected)
            assert len(actual_deepstack) == len(expected_deepstack)
            for got, want in zip(actual_deepstack, expected_deepstack):
                assert torch.equal(got, want)


@pytest.mark.parametrize("name", ["fast_pos_embed_interpolate", "rot_pos_emb"])
def test_each_grid_is_built_once(monkeypatch, name):
    _stock, fast = _vision_pair()
    calls = _count_stock_calls(monkeypatch, name)
    grid_thw = torch.tensor(_MIXED_GRIDS)

    getattr(fast, name)(grid_thw)
    assert calls[0] == len({tuple(row) for row in _MIXED_GRIDS})

    getattr(fast, name)(grid_thw)
    getattr(fast, name)(torch.tensor(_SAME_GRIDS))
    assert calls[0] == len({tuple(row) for row in _MIXED_GRIDS})


def test_trainable_pos_embed_is_not_cached(monkeypatch):
    _stock, fast = _vision_pair()
    fast.pos_embed.weight.requires_grad_(True)
    calls = _count_stock_calls(monkeypatch, "fast_pos_embed_interpolate")
    grid_thw = torch.tensor(_SAME_GRIDS)

    for expected_calls in (1, 2):  # the whole batch goes to the stock method each time
        out = fast.fast_pos_embed_interpolate(grid_thw)
        assert calls[0] == expected_calls
        assert out.requires_grad

    out.sum().backward()
    assert fast.pos_embed.weight.grad is not None
    assert "_gr00t_pos_embed_blocks" not in fast.__dict__


def test_in_place_weight_update_rebuilds_table():
    stock, fast = _vision_pair()
    grid_thw = torch.tensor(_SAME_GRIDS)
    stale = fast.fast_pos_embed_interpolate(grid_thw)

    # What load_state_dict does: copy new values into the existing parameter.
    new_weight = torch.randn_like(stock.pos_embed.weight)
    with torch.no_grad():
        stock.pos_embed.weight.copy_(new_weight)
        fast.pos_embed.weight.copy_(new_weight)

    fresh = fast.fast_pos_embed_interpolate(grid_thw)
    assert not torch.equal(fresh, stale)
    assert torch.equal(fresh, stock.fast_pos_embed_interpolate(grid_thw))


def test_dtype_cast_rebuilds_table():
    stock, fast = _vision_pair()
    grid_thw = torch.tensor(_SAME_GRIDS)
    fast.fast_pos_embed_interpolate(grid_thw)

    stock.pos_embed.double()
    fast.pos_embed.double()

    out = fast.fast_pos_embed_interpolate(grid_thw)
    assert out.dtype == torch.float64
    assert torch.equal(out, stock.fast_pos_embed_interpolate(grid_thw))


def test_cache_stays_bounded(monkeypatch):
    stock, fast = _vision_pair()
    monkeypatch.setattr(qwen3_backbone, "_POSITION_CACHE_MAX_GRIDS", 2)

    for height in (4, 6, 8, 10, 12):
        grid_thw = torch.tensor([[1, height, 8], [1, 8, height]])
        assert torch.equal(fast.rot_pos_emb(grid_thw), stock.rot_pos_emb(grid_thw))
        assert len(fast.__dict__["_gr00t_rot_pos_blocks"]) <= 2


def test_cached_table_survives_inference_mode_then_grad():
    """A block built under inference_mode must not be reused where autograd records."""
    stock, fast = _vision_pair()
    grid_thw = torch.tensor(_SAME_GRIDS)
    with torch.inference_mode():
        fast.fast_pos_embed_interpolate(grid_thw)

    scale = torch.ones((), requires_grad=True)
    out = fast.fast_pos_embed_interpolate(grid_thw) * scale
    out.sum().backward()  # would raise on an inference tensor
    assert torch.equal(out.detach(), stock.fast_pos_embed_interpolate(grid_thw))


def _vl_model() -> torch.nn.Module:
    torch.manual_seed(0)
    vision = _vision_config()
    config = Qwen3VLConfig(
        vision_config=vision.to_dict(),
        text_config={
            "vocab_size": 64,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 128,
            "rope_scaling": {"rope_type": "default", "mrope_section": [2, 1, 1]},
        },
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
    )
    return Qwen3VLModel(config).eval()


def _rope_inputs(config, device: torch.device | str = "cpu"):
    """Two left-padded samples with two and one images of different grid sizes."""
    merge = config.vision_config.spatial_merge_size
    grids = [[1, 8, 8], [1, 4, 12], [1, 8, 8]]
    tokens_per_image = [(t * h * w) // merge**2 for t, h, w in grids]

    def image(tokens: int) -> list[int]:
        return [config.vision_start_token_id, *[config.image_token_id] * tokens, 63]

    samples = [
        [1, 2, *image(tokens_per_image[0]), 3, *image(tokens_per_image[1]), 4, 5],
        [1, *image(tokens_per_image[2]), 6],
    ]
    width = max(len(sample) for sample in samples)
    input_ids = torch.tensor([[0] * (width - len(s)) + s for s in samples], device=device)
    attention_mask = torch.tensor(
        [[0] * (width - len(s)) + [1] * len(s) for s in samples], device=device
    )
    return input_ids, torch.tensor(grids, device=device), attention_mask


def test_rope_index_on_cpu_is_the_stock_call():
    stock = _vl_model()
    fast = copy.deepcopy(stock)
    fast.__class__ = _Qwen3VLModelHostRopeIndex
    input_ids, image_grid_thw, attention_mask = _rope_inputs(stock.config)

    want = stock.get_rope_index(input_ids, image_grid_thw, None, attention_mask=attention_mask)
    got = fast.get_rope_index(input_ids, image_grid_thw, None, attention_mask=attention_mask)
    for g, w in zip(got, want):
        assert torch.equal(g, w)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_rope_index_from_cuda_inputs_matches_stock():
    stock = _vl_model().cuda()
    fast = copy.deepcopy(stock)
    fast.__class__ = _Qwen3VLModelHostRopeIndex
    input_ids, image_grid_thw, attention_mask = _rope_inputs(stock.config, "cuda")

    want = stock.get_rope_index(input_ids, image_grid_thw, None, attention_mask=attention_mask)
    got = fast.get_rope_index(input_ids, image_grid_thw, None, attention_mask=attention_mask)
    for g, w in zip(got, want):
        assert g.device == w.device
        assert torch.equal(g, w)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_position_tables_match_stock_on_cuda():
    stock, fast = _vision_pair()
    stock, fast = stock.cuda(), fast.cuda()
    grid_thw = torch.tensor(_MIXED_GRIDS, device="cuda")
    for name in ("fast_pos_embed_interpolate", "rot_pos_emb"):
        expected = getattr(stock, name)(grid_thw)
        for _ in range(2):
            actual = getattr(fast, name)(grid_thw)
            assert actual.device == expected.device
            assert torch.equal(actual, expected)


def test_backbone_swaps_only_stock_classes():
    vl_model = _vl_model()
    backbone = types.SimpleNamespace(
        model=types.SimpleNamespace(visual=vl_model.visual, model=vl_model)
    )
    state_before = {name: value.clone() for name, value in vl_model.state_dict().items()}

    Qwen3Backbone._apply_position_fast_paths(backbone)

    assert type(vl_model.visual) is _Qwen3VLVisionModelCachedPositions
    assert type(vl_model) is _Qwen3VLModelHostRopeIndex
    state_after = vl_model.state_dict()
    assert list(state_after) == list(state_before)
    assert all(torch.equal(state_after[name], state_before[name]) for name in state_before)

    # Idempotent, and a module that is not the stock class is left alone.
    Qwen3Backbone._apply_position_fast_paths(backbone)
    assert type(vl_model.visual) is _Qwen3VLVisionModelCachedPositions
    other = types.SimpleNamespace(model=types.SimpleNamespace(visual=torch.nn.Identity()))
    Qwen3Backbone._apply_position_fast_paths(other)
    assert type(other.model.visual) is torch.nn.Identity
