#!/usr/bin/env python3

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

"""
Benchmark script for GR00T inference timing.

Measures component-wise timing for:
- Data Processing: VLAStepData preparation and collation
- Backbone (VLM): Qwen3-VL forward pass
- Action Head (DiT): Flow-matching diffusion model
- E2E: Full end-to-end inference

Supports six inference modes:
1. PyTorch Eager: Standard PyTorch execution
2. torch.compile: PyTorch 2.0+ JIT compilation with max-autotune
3. TensorRT (DiT-only): Optimized DiT action head using TensorRT engine
4. TensorRT (Full Pipeline): All 6 components in TRT (ViT + LLM + Action Head)
5. TensorRT (Action Head): Action head engines with the backbone in PyTorch
6. TensorRT (vit_llm_only): ViT + LLM in TRT, action head in PyTorch (use on Spark/sm121)

Usage:
    # Basic benchmark (Eager + torch.compile)
    python scripts/deployment/benchmark_inference.py \
        --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10

    # With DiT-only TRT
    python scripts/deployment/benchmark_inference.py \
        --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 \
        --trt-engine-path ./gr00t_trt_deployment/engines/dit_bf16.engine

    # With full-pipeline TRT (6 engines)
    python scripts/deployment/benchmark_inference.py \
        --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 \
        --trt-engine-path ./gr00t_trt_deployment/engines \
        --trt-mode n17_full_pipeline
"""

from dataclasses import dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import gr00t
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import MessageType, VLAStepData
from gr00t.deployment.benchmark_options import (
    configure_denoising_steps,
    require_matching_denoising_steps,
    resolve_compile_target,
    resolve_denoising_override,
    resolve_operator_profile,
    resolve_parity_validation,
)
from gr00t.deployment.modes import BenchmarkMode
from gr00t.policy.gr00t_policy import Gr00tPolicy
import numpy as np
import torch
import tyro


# Ensure scripts/deployment/ is on sys.path for sibling module imports
_DEPLOY_DIR = os.path.dirname(os.path.abspath(__file__))
if _DEPLOY_DIR not in sys.path:
    sys.path.insert(0, _DEPLOY_DIR)
from trt._trt_contract import resolve_batch_size  # noqa: E402


def load_observation(path, template):
    """Require the saved observation to retain the dataset's modality contract."""
    expected = {
        f"observation.{group}.{key}": (group, key, np.asarray(value))
        for group, values in template.items()
        for key, value in values.items()
    }
    observation = {group: {} for group in template}
    with np.load(path, allow_pickle=False) as saved:
        actual = {key for key in saved.files if key.startswith("observation.")}
        if actual != set(expected):
            raise ValueError("Saved observation modalities do not match the dataset")
        for name, (group, key, reference) in expected.items():
            value = saved[name]
            if value.shape != reference.shape or value.dtype != reference.dtype:
                raise ValueError(f"Saved observation shape/dtype mismatch: {name}")
            observation[group][key] = value.tolist() if group == "language" else value.copy()
    return observation


def save_data_processing_reference(path, contract, times_ms):
    payload = {"schema_version": 1, "contract": contract, "times_ms": list(times_ms)}
    Path(path).write_text(json.dumps(payload, indent=2))


def load_data_processing_reference(path, contract):
    payload = json.loads(Path(path).read_text())
    if payload.get("schema_version") != 1 or payload.get("contract") != contract:
        raise ValueError("Preprocessing reference device/model/input configuration does not match")
    times = payload.get("times_ms", [])
    if len(times) != contract["configuration"]["num_iterations"] or any(
        not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
        for value in times
    ):
        raise ValueError("Preprocessing reference must contain complete finite positive samples")
    return times


def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rec_to_dtype(x, dtype):
    """Recursively convert all floating point tensors to the given dtype."""
    if isinstance(x, torch.Tensor) and torch.is_floating_point(x):
        return x.to(dtype=dtype)
    elif isinstance(x, dict) or hasattr(x, "items"):
        return {k: _rec_to_dtype(v, dtype) for k, v in x.items()}
    elif isinstance(x, list):
        return [_rec_to_dtype(v, dtype) for v in x]
    else:
        return x


def prepare_model_inputs(policy, observation, return_states=False):
    """
    Prepare inputs for the model, mimicking what happens inside _get_action.
    Returns collated_inputs that can be passed to model.get_action()

    Args:
        policy: The Gr00tPolicy instance
        observation: Dict with "video", "state", "language" keys
        return_states: If True, also return the states list (for action denormalization)

    Returns:
        collated_inputs if return_states=False, else (collated_inputs, states)
    """
    unbatched_obs = []
    batch_size = observation["video"][list(observation["video"].keys())[0]].shape[0]
    for i in range(batch_size):
        unbatched_value = {
            "video": {k: v[i] for k, v in observation["video"].items()},
            "state": {k: v[i] for k, v in observation["state"].items()},
            "language": {k: v[i] for k, v in observation["language"].items()},
        }
        unbatched_obs.append(unbatched_value)

    processed_inputs = []
    states = []
    for obs in unbatched_obs:
        vla_step_data = VLAStepData(
            images=obs["video"],
            states=obs["state"],
            actions={},
            text=obs["language"][policy.language_key][0],
            embodiment=policy.embodiment_tag,
        )
        states.append(vla_step_data.states)
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": vla_step_data}]
        processed_inputs.append(policy.processor(messages))

    collated_inputs = policy.collate_fn(processed_inputs)
    collated_inputs = collated_inputs["inputs"]
    collated_inputs = _rec_to_dtype(collated_inputs, dtype=torch.bfloat16)

    if return_states:
        return collated_inputs, states
    return collated_inputs


def get_device_name():
    """Get short device name for table."""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        # Shorten common names
        if "H100" in name:
            return "H100"
        elif "A100" in name:
            return "A100"
        elif "RTX 5090" in name:
            return "RTX 5090"
        elif "RTX 4090" in name:
            return "RTX 4090"
        elif "RTX 3090" in name:
            return "RTX 3090"
        elif "Orin" in name:
            return "Jetson Orin"
        else:
            # Return first meaningful part
            return name.split()[1] if len(name.split()) > 1 else name
    return "CPU"


def compute_e2e_from_components(components):
    """Compute E2E timing as sum of components (more stable than separate measurement)."""
    return components["data_processing"] + components["backbone"] + components["action_head"]


def benchmark_data_processing(policy, observation, num_iterations=20, warmup=10):
    """
    Benchmark data processing separately with proper warmup.
    Data processing is CPU-bound and needs more warmup iterations.

    Args:
        policy: The Gr00tPolicy instance
        observation: Either a single observation dict OR a list of observation dicts (trajectory)
        num_iterations: Number of benchmark iterations
        warmup: Number of warmup iterations

    If observation is a list (trajectory), cycles through observations during benchmarking.
    """
    import gc

    # Handle both single observation and trajectory (list of observations)
    if isinstance(observation, list):
        observations = observation
    else:
        observations = [observation]

    num_obs = len(observations)

    # Force GC before warmup to reduce variance
    gc.collect()

    # Warmup - helps with CPU caching and JIT for consistent benchmarks
    # For trajectory mode, warmup benefit is reduced since each observation is different
    if warmup > 0:
        for i in range(warmup):
            obs = observations[i % num_obs]
            _ = prepare_model_inputs(policy, obs)
        # Force GC after warmup
        gc.collect()

    # Benchmark
    times = []
    for i in range(num_iterations):
        obs = observations[i % num_obs]
        start = time.perf_counter()
        _ = prepare_model_inputs(policy, obs)
        end = time.perf_counter()
        times.append(end - start)

    return np.array(times) * 1000


def benchmark_components(policy, observation, num_iterations=20, warmup=3):
    """
    Benchmark component-wise timing.
    Returns dict with times for: backbone, action_head

    Args:
        policy: The Gr00tPolicy instance
        observation: Either a single observation dict OR a list of observation dicts (trajectory)
        num_iterations: Number of benchmark iterations
        warmup: Number of warmup iterations

    If observation is a list (trajectory), cycles through observations during benchmarking.
    """
    import gc

    # Handle both single observation and trajectory (list of observations)
    if isinstance(observation, list):
        observations = observation
    else:
        observations = [observation]

    num_obs = len(observations)

    # Prepare inputs once for backbone/action_head warmup
    collated_inputs = prepare_model_inputs(policy, observations[0])

    # Warmup backbone + action head
    for i in range(warmup):
        obs = observations[i % num_obs]
        collated_inputs = prepare_model_inputs(policy, obs)
        with torch.inference_mode():
            backbone_inputs, action_inputs = policy.model.prepare_input(collated_inputs)
            backbone_outputs = policy.model.backbone(backbone_inputs)
            _ = policy.model.action_head.get_action(backbone_outputs, action_inputs)
    torch.cuda.synchronize()

    # Force GC before timing
    gc.collect()

    # Benchmark backbone and action head (GPU-bound)
    backbone_times = []
    action_head_times = []
    profile_enabled = os.getenv("GR00T_TORCH_PROFILE", "0") == "1"
    backbone_profiler = None
    action_profiler = None

    for i in range(num_iterations):
        obs = observations[i % num_obs]
        collated_inputs = prepare_model_inputs(policy, obs)

        # Optional one-iteration operator profile. Keep it disabled by default
        # because profiler instrumentation perturbs latency measurements.
        # Backbone timing
        torch.cuda.synchronize()
        if profile_enabled and i == 0:
            backbone_profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=True,
                with_stack=False,
            )
            backbone_profiler.start()
        start = time.perf_counter()
        with torch.inference_mode():
            backbone_inputs, action_inputs = policy.model.prepare_input(collated_inputs)
            backbone_outputs = policy.model.backbone(backbone_inputs)
        torch.cuda.synchronize()
        end = time.perf_counter()
        backbone_times.append(end - start)

        if backbone_profiler is not None:
            torch.cuda.synchronize()
            backbone_profiler.stop()
            print(
                "\nOptional backbone operator profile (one iteration, sorted by self CUDA time):\n"
                + backbone_profiler.key_averages(group_by_input_shape=True).table(
                    sort_by="self_cuda_time_total", row_limit=30
                )
            )
            backbone_profiler = None

        # Action head timing
        torch.cuda.synchronize()
        if profile_enabled and i == 0:
            action_profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=True,
                with_stack=False,
            )
            action_profiler.start()
        start = time.perf_counter()
        with torch.inference_mode():
            _ = policy.model.action_head.get_action(backbone_outputs, action_inputs)
        torch.cuda.synchronize()
        end = time.perf_counter()
        action_head_times.append(end - start)

        if action_profiler is not None:
            torch.cuda.synchronize()
            action_profiler.stop()
            print(
                "\nOptional action-head operator profile (one iteration, sorted by self CUDA time):\n"
                + action_profiler.key_averages(group_by_input_shape=True).table(
                    sort_by="self_cuda_time_total", row_limit=30
                )
            )
            action_profiler = None

    return {
        "backbone": np.array(backbone_times) * 1000,
        "action_head": np.array(action_head_times) * 1000,
    }


def benchmark_policy_e2e(policy, observation, num_iterations=20, warmup=10):
    """Time a complete local policy call, including processing and action decoding."""
    observations = observation if isinstance(observation, list) else [observation]
    samples = []
    for index in range(warmup + num_iterations):
        obs = observations[index % len(observations)]
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            policy.get_action(obs)
        torch.cuda.synchronize()
        if index >= warmup:
            samples.append((time.perf_counter() - started) * 1000)
    return {"e2e": np.array(samples)}


def benchmark_backend(
    policy, observation, num_iterations, warmup, flat_e2e, processing, *, operator_profile=False
):
    if operator_profile:
        # This pass emits operator tables, never latency samples.
        benchmark_components(policy, observation, 1, warmup)
        return None
    if flat_e2e:
        return benchmark_policy_e2e(policy, observation, num_iterations, warmup)
    components = benchmark_components(policy, observation, num_iterations, warmup)
    components["data_processing"] = processing
    components["e2e"] = compute_e2e_from_components(components)
    return components


def configure_compilation(action_head, target):
    if target == "action_head":
        compiled = torch.compile(action_head.get_action_with_features, mode="max-autotune")
        horizon, action_dim = action_head.config.action_horizon, action_head.action_dim

        def run_with_noise(*, backbone_features, initial_noise=None, **kwargs):
            # Supply noise from outside the compiled graph in both timing and parity.
            if initial_noise is None:
                initial_noise = torch.randn(
                    (backbone_features.shape[0], horizon, action_dim),
                    dtype=backbone_features.dtype,
                    device=backbone_features.device,
                )
            return compiled(
                backbone_features=backbone_features, initial_noise=initial_noise, **kwargs
            )

        action_head.get_action_with_features = run_with_noise
    else:
        action_head.model.forward = torch.compile(action_head.model.forward, mode="max-autotune")
        if target == "dit_plus_io":
            for layer in (action_head.action_encoder, action_head.action_decoder):
                layer.forward = torch.compile(layer.forward, mode="max-autotune")


@torch.inference_mode()
def run_action_head_parity_sample(policy, observation, seed, noise_cpu=None):
    inputs = prepare_model_inputs(policy, observation)
    backbone_inputs, action_inputs = policy.model.prepare_input(inputs)
    backbone_output = policy.model.backbone(backbone_inputs)
    head = policy.model.action_head
    features = head._encode_features(backbone_output, action_inputs)
    embeds = features.backbone_features
    if noise_cpu is None:
        # Private generator: the parity sample must not change subsequent timing's RNG state.
        generator = torch.Generator(device=embeds.device).manual_seed(seed)
        noise = torch.randn(
            (embeds.shape[0], head.config.action_horizon, head.action_dim),
            dtype=embeds.dtype,
            device=embeds.device,
            generator=generator,
        )
    else:
        noise = noise_cpu.to(device=embeds.device)
    output = head.get_action_with_features(
        backbone_features=embeds,
        state_features=features.state_features,
        embodiment_id=action_inputs.embodiment_id,
        backbone_output=backbone_output,
        action_input=action_inputs,
        initial_noise=noise,
    )["action_pred"]
    return noise.detach().cpu(), output.detach().cpu()


def compare_compiled_action_head(eager, compiled, *, atol, rtol):
    if eager.shape != compiled.shape or eager.dtype != compiled.dtype or eager.numel() == 0:
        raise RuntimeError("Parity requires equal, nonempty output shapes and equal dtypes.")
    eager_values, compiled_values = eager.double(), compiled.double()
    if not torch.isfinite(eager_values).all() or not torch.isfinite(compiled_values).all():
        raise RuntimeError("Parity requires finite eager and compiled outputs.")
    delta = (compiled_values - eager_values).abs()
    cosine = torch.nn.functional.cosine_similarity(
        eager_values.flatten(), compiled_values.flatten(), dim=0
    )
    passed = None
    if atol is not None and rtol is not None:
        passed = bool((delta <= atol + rtol * eager_values.abs()).all().item())
    return {
        "shape": list(eager.shape),
        "max_abs_error": float(delta.max().item()),
        "mean_abs_error": float(delta.mean().item()),
        "cosine_similarity": float(cosine.item()),
        "atol": atol,
        "rtol": rtol,
        "passed": passed,
    }


def report_backend(results, name, components, policy_steps, flat_e2e):
    if components is None:
        return
    components["policy_denoising_steps"] = policy_steps
    results[name] = components
    e2e_median = np.median(components["e2e"])
    print(f"  E2E:             {e2e_median:.0f} ms ({1000 / e2e_median:.1f} Hz)")
    if not flat_e2e:
        print(f"  Data Processing: {np.median(components['data_processing']):.0f} ms")
        print(f"  Backbone:        {np.median(components['backbone']):.0f} ms")
        print(f"  Action Head:     {np.median(components['action_head']):.0f} ms")


def print_markdown_table(results, device_name):
    """Print results as a markdown table using median for robustness."""
    print("\n" + "=" * 100)
    print("MARKDOWN TABLE (copy/paste into README)")
    print("=" * 100)
    print("\nGR00T N1.7 Inference Timing:\n")
    print("| Device | Mode | Policy denoising steps | E2E |")
    print("|--------|------|------------------------|-----|")
    for mode, data in results.items():
        if "e2e" not in data:
            continue
        steps = data.get("policy_denoising_steps", "not recorded")
        print(f"| {device_name} | {mode} | {steps} | {np.median(data['e2e']):.1f} ms |")


@dataclass
class BenchmarkConfig:
    """Configuration for GR00T inference benchmarking."""

    model_path: str = "checkpoints/GR00T-N1.7-LIBERO/libero_10"
    """Path to model checkpoint (local path, e.g. checkpoints/GR00T-N1.7-LIBERO/libero_10)."""

    dataset_path: str | None = None
    """Path to dataset. Defaults to demo_data/libero_demo."""

    embodiment_tag: str = "libero_sim"
    """Embodiment tag to use."""

    trt_engine_path: str | None = None
    """Path to TensorRT engine. If not provided, TensorRT benchmark is skipped."""

    num_iterations: int = 20
    """Number of benchmark iterations."""

    warmup: int = 5
    """Number of untimed warmup iterations per backend (minimum 10)."""

    seed: int = 42
    """Random seed for reproducibility."""

    trt_mode: BenchmarkMode = BenchmarkMode.dit_only
    """TRT mode: 'dit_only', 'action_head' (backbone in PyTorch), 'n17_full_pipeline', or 'vit_llm_only' (ViT+LLM TRT, action head in PyTorch — use on Spark/sm121)."""

    observation_path: str | None = None
    """Frozen raw observation NPZ; preprocessing still runs inside every policy call."""

    flat_e2e: bool = False
    """Measure the complete policy call instead of adding separately timed stages."""

    skip_compile: bool = False
    """Skip torch.compile benchmark (can take a while due to JIT compilation)."""

    parity_atol: float | None = None
    """Absolute tolerance against eager; required for experimental compile targets."""

    parity_rtol: float | None = None
    """Relative tolerance against eager; required for experimental compile targets."""

    batch_size: int = 1
    """Batch size for TRT inference. Must match the batch size used during ONNX export."""

    data_processing_reference_path: str | None = None
    """Save preprocessing samples for reuse by another invocation on the same device/input."""

    reuse_data_processing: bool = False
    """Load saved preprocessing samples instead of measuring them again."""

    use_trajectory: bool = False
    """Benchmark on full trajectory instead of single data point. This cycles through all steps in an episode for more realistic benchmarking."""


def main(args: BenchmarkConfig | None = None):
    if args is None:
        args = tyro.cli(BenchmarkConfig)

    marker = getattr(getattr(torch, "compiler", None), "cudagraph_mark_step_begin", None)
    compile_target = resolve_compile_target(
        os.environ, skip_compile=args.skip_compile, marker_available=callable(marker)
    )

    override_steps = resolve_denoising_override(
        os.environ, has_trt_engine=bool(args.trt_engine_path)
    )

    parity_enabled = resolve_parity_validation(
        os.environ, target=compile_target, atol=args.parity_atol, rtol=args.parity_rtol
    )

    operator_profile = resolve_operator_profile(os.environ, flat_e2e=args.flat_e2e)
    if args.num_iterations < 1:
        raise ValueError("--num-iterations must be positive.")
    if operator_profile:
        print("Operator trace only; no latency rows will be reported.")
    elif args.use_trajectory:
        print("Trajectory latency can include recompilation; it is not labeled steady-state.")

    policy_trt = None
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("ERROR: No CUDA GPU detected. Benchmarking requires a GPU.")
        sys.exit(1)
    device_name = get_device_name()

    # Default dataset path
    if args.dataset_path is None:
        repo_path = os.path.dirname(os.path.dirname(gr00t.__file__))
        args.dataset_path = os.path.join(repo_path, "demo_data/libero_demo")

    print("=" * 100)
    print("GR00T INFERENCE BENCHMARK")
    print("=" * 100)
    print(
        f"Device: {device_name} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})"
    )
    print(f"Model: {args.model_path}")
    print(f"Dataset: {args.dataset_path}")
    print(f"Iterations: {args.num_iterations}")
    print(f"Warmup: {args.warmup}")
    print(f"Use Trajectory: {args.use_trajectory}")
    print()

    # Load dataset and prepare observation
    print("Loading policy...")
    policy = Gr00tPolicy(
        model_path=args.model_path,
        embodiment_tag=EmbodimentTag.resolve(args.embodiment_tag),
        device=device,
        strict=True,
    )

    denoising_steps = configure_denoising_steps(policy.model.action_head, override_steps)
    action_horizon = policy.model.action_head.action_horizon
    print(f"Action Horizon: {action_horizon}")
    print(f"Denoising Steps: {denoising_steps}")

    if args.trt_engine_path:
        resolve_batch_size(args.trt_engine_path, args.batch_size, source="benchmark_inference")

    modality_config = policy.get_modality_config()
    dataset = LeRobotEpisodeLoader(
        dataset_path=args.dataset_path,
        modality_configs=modality_config,
    )

    episode_data = dataset[0]

    if args.use_trajectory:
        # Load all steps from the episode for trajectory-based benchmarking
        # episode_data is a pandas DataFrame, so len() gives the number of steps
        trajectory_length = len(episode_data)

        observations = []
        for step_idx in range(trajectory_length):
            try:
                step_data = extract_step_data(
                    episode_data,
                    step_index=step_idx,
                    modality_configs=modality_config,
                    embodiment_tag=EmbodimentTag.resolve(args.embodiment_tag),
                    allow_padding=False,
                )
                obs = {
                    "video": {k: np.stack(step_data.images[k])[None] for k in step_data.images},
                    "state": {k: step_data.states[k][None] for k in step_data.states},
                    "language": {modality_config["language"].modality_keys[0]: [[step_data.text]]},
                }
                observations.append(obs)
            except Exception:
                # Stop if we can't extract more steps (e.g., due to video frame requirements)
                break

        if not observations:
            raise ValueError("--use-trajectory did not yield any complete observations.")
        print(f"Loaded trajectory with {len(observations)} steps")
        observation = observations  # Pass list to benchmark functions
    else:
        step_data = extract_step_data(
            episode_data,
            step_index=0,
            modality_configs=modality_config,
            embodiment_tag=EmbodimentTag.resolve(args.embodiment_tag),
            allow_padding=False,
        )

        observation = {
            "video": {k: np.stack(step_data.images[k])[None] for k in step_data.images},
            "state": {k: step_data.states[k][None] for k in step_data.states},
            "language": {modality_config["language"].modality_keys[0]: [[step_data.text]]},
        }

    if args.observation_path:
        if args.use_trajectory:
            raise ValueError("A frozen observation cannot be used with trajectory timing")
        observation = load_observation(args.observation_path, observation)

    # Tile observations to match the batch size baked into TRT engines
    if args.batch_size > 1:
        from trt.verify_n1d7_trt import _tile_observation

        print(f"Tiling observations to batch_size={args.batch_size}")
        if isinstance(observation, list):
            observation = [_tile_observation(obs, args.batch_size) for obs in observation]
        else:
            observation = _tile_observation(observation, args.batch_size)

    # Capture the actual processed input contract outside timed regions.
    first_observation = observation[0] if isinstance(observation, list) else observation
    processed = prepare_model_inputs(policy, first_observation)
    tensors = {}

    def record_inputs(value, path="inputs"):
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            entry = {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "sha256": hashlib.sha256(
                    tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
                ).hexdigest(),
            }
            if "grid_thw" in path:
                entry["values"] = tensor.tolist()
            tensors[path] = entry
        elif hasattr(value, "items"):
            for key, child in sorted(value.items()):
                record_inputs(child, f"{path}.{key}")
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                record_inputs(child, f"{path}.{index}")

    record_inputs(processed)
    # Retain inputs outside timed calls to diagnose decoder/preprocessor drift
    # between native software stacks before accepting a uniform device table.
    if args.flat_e2e and args.trt_engine_path:
        diagnostics = {}
        for group in ("video", "state", "language"):
            for key, value in first_observation[group].items():
                diagnostics[f"observation.{group}.{key}"] = np.asarray(value)
        for key, value in processed.items():
            if isinstance(value, torch.Tensor):
                tensor = value.detach().cpu()
                diagnostics[f"processed.{key}"] = (
                    tensor.float().numpy() if tensor.dtype == torch.bfloat16 else tensor.numpy()
                )
        diagnostic_path = Path(args.trt_engine_path).parent / "benchmark_inputs.npz"
        np.savez_compressed(diagnostic_path, **diagnostics)
    configuration = {
        "action_horizon": action_horizon,
        "denoising_steps": denoising_steps,
        "dit_blocks": len(policy.model.action_head.model.transformer_blocks),
        "batch_size": args.batch_size,
        "camera_shapes": {
            key: list(value.shape) for key, value in first_observation["video"].items()
        },
        "processed_inputs": tensors,
        "num_iterations": args.num_iterations,
        "requested_warmup": args.warmup,
        "effective_warmup": max(args.warmup, 10),
        "seed": args.seed,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "use_trajectory": args.use_trajectory,
        "observation_selection": "episode 0, step 0" if not args.use_trajectory else "episode 0",
        "e2e_definition": (
            "median synchronized complete local policy call, including preprocessing and action decoding"
            if args.flat_e2e
            else "median of per-iteration data-processing + backbone + action-head times"
        ),
    }
    print("Benchmark configuration: " + json.dumps(configuration, sort_keys=True))
    del processed
    effective_warmup = max(args.warmup, 10)
    results = {}

    shared_data_processing_times = None
    if not args.flat_e2e and not operator_profile:
        # ========================================
        # 0. Benchmark Data Processing (shared across all modes)
        # ========================================
        # Data processing is the same regardless of inference mode (PyTorch/compile/TensorRT)
        # so we benchmark it once with proper warmup to get consistent measurements
        print("\n" + "-" * 50)
        print("Benchmarking Data Processing (shared across all modes)...")
        print("-" * 50)

        import platform

        processing_contract = {
            "device": torch.cuda.get_device_name(0),
            "host": platform.node(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "model_path": os.path.abspath(args.model_path),
            "configuration": configuration,
        }
        if args.reuse_data_processing:
            if not args.data_processing_reference_path:
                raise ValueError("Reusing preprocessing requires --data-processing-reference-path")
            shared_data_processing_times = np.array(
                load_data_processing_reference(
                    args.data_processing_reference_path, processing_contract
                )
            )
            print("Reusing the paired run's exact preprocessing samples.")
        else:
            shared_data_processing_times = benchmark_data_processing(
                policy, observation, args.num_iterations, warmup=10
            )
            if args.data_processing_reference_path:
                save_data_processing_reference(
                    args.data_processing_reference_path,
                    processing_contract,
                    shared_data_processing_times.tolist(),
                )
        print(
            f"  Data Processing: {np.mean(shared_data_processing_times):.2f} ± {np.std(shared_data_processing_times):.2f} ms"
        )

    # ========================================
    # 1. PyTorch Eager
    # ========================================
    print("\n" + "-" * 50)
    print("Benchmarking PyTorch Eager...")
    print("-" * 50)

    components = benchmark_backend(
        policy,
        observation,
        args.num_iterations,
        effective_warmup,
        args.flat_e2e,
        shared_data_processing_times,
        operator_profile=operator_profile,
    )
    report_backend(results, "PyTorch Eager", components, denoising_steps, args.flat_e2e)

    # ========================================
    # 2. torch.compile
    # ========================================
    if compile_target is not None:
        print("\n" + "-" * 50)
        print("Benchmarking torch.compile (mode='max-autotune')...")
        print("(This may take a while due to JIT compilation on first run)")
        print("-" * 50)

        if parity_enabled:
            parity_noise_cpu, parity_eager_cpu = run_action_head_parity_sample(
                policy, first_observation, args.seed
            )

        # Free the eager policy before loading the compiled instance to avoid
        # holding two full model copies in GPU memory simultaneously (OOM on Orin).
        del policy
        gc.collect()
        torch.cuda.empty_cache()

        policy_compiled = Gr00tPolicy(
            model_path=args.model_path,
            embodiment_tag=EmbodimentTag.resolve(args.embodiment_tag),
            device=device,
            strict=True,
        )
        compiled_steps = configure_denoising_steps(
            policy_compiled.model.action_head, override_steps
        )
        require_matching_denoising_steps(denoising_steps, compiled_steps)
        configure_compilation(policy_compiled.model.action_head, compile_target)
        if parity_enabled:
            _, parity_compiled_cpu = run_action_head_parity_sample(
                policy_compiled, first_observation, args.seed, noise_cpu=parity_noise_cpu
            )
            parity = compare_compiled_action_head(
                parity_eager_cpu, parity_compiled_cpu, atol=args.parity_atol, rtol=args.parity_rtol
            )
            print("  Action-head parity: " + json.dumps(parity, sort_keys=True))
            if parity["passed"] is False:
                raise RuntimeError(f"{compile_target} failed parity; no compiled timing reported.")

        # Compilation occurs during untimed warmup, with the same count as other modes.
        components = benchmark_backend(
            policy_compiled,
            observation,
            args.num_iterations,
            effective_warmup,
            args.flat_e2e,
            shared_data_processing_times,
            operator_profile=operator_profile,
        )
        report_backend(
            results, f"torch.compile ({compile_target})", components, compiled_steps, args.flat_e2e
        )

    # ========================================
    # 3. TensorRT (if available)
    # ========================================
    if args.trt_engine_path and os.path.exists(args.trt_engine_path):
        trt_label = f"TensorRT ({args.trt_mode})"
        print("\n" + "-" * 50)
        print(f"Benchmarking {trt_label}...")
        print("-" * 50)

        # Free whichever policy is still in memory before loading TRT, to avoid
        # holding two full model copies in GPU memory simultaneously (OOM on Orin).
        try:
            del policy_compiled
        except NameError:
            pass
        try:
            del policy
        except NameError:
            pass
        gc.collect()
        torch.cuda.empty_cache()

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        policy_trt = Gr00tPolicy(
            model_path=args.model_path,
            embodiment_tag=EmbodimentTag.resolve(args.embodiment_tag),
            device=device,
            strict=True,
        )

        from trt.trt_model_forward import setup_tensorrt_engines

        # Verification and benchmarking share metadata-aware bindings and dtypes.
        setup_tensorrt_engines(policy_trt, args.trt_engine_path, mode=args.trt_mode)

        # TensorRT needs extra warmup for engine initialization and CUDA context setup
        trt_warmup = effective_warmup
        components = benchmark_backend(
            policy_trt,
            observation,
            args.num_iterations,
            trt_warmup,
            args.flat_e2e,
            shared_data_processing_times,
            operator_profile=operator_profile,
        )
        # This is the policy setting, not a claim about the exported engine's steps.
        report_backend(
            results,
            trt_label,
            components,
            policy_trt.model.action_head.num_inference_timesteps,
            args.flat_e2e,
        )
    elif args.trt_engine_path:
        print(f"\nTensorRT engine not found: {args.trt_engine_path}")
        print("To build engines for full pipeline, run:")
        print(
            "  python -m scripts.deployment.trt.export_onnx_n1d7 --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10"
            " --dataset-path demo_data/libero_demo --output-dir ./gr00t_trt_deployment/onnx --export-mode full_pipeline"
        )
        print(
            "  python -m scripts.deployment.trt.build_tensorrt_engine --mode full_pipeline"
            " --onnx-dir ./gr00t_trt_deployment/onnx --engine-dir ./gr00t_trt_deployment/engines --precision bf16"
        )

    # ========================================
    # Print Summary Tables
    # ========================================
    if results and not operator_profile:
        print_markdown_table(results, device_name)

        # Detailed summary
        print("\n" + "=" * 100)
        print("DETAILED SUMMARY")
        print("=" * 100)
        print(
            f"\nHardware: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}"
        )
        print(f"Model: {args.model_path}")
        print(f"Action Horizon: {action_horizon}")

        for mode, data in results.items():
            if "e2e" not in data:
                continue
            print(f"\n{mode}:")
            print(f"  Policy denoising steps: {data.get('policy_denoising_steps', 'not recorded')}")
            e2e = data["e2e"]
            print(
                f"  E2E:             median={np.median(e2e):.1f} ms, mean={np.mean(e2e):.1f} ± {np.std(e2e):.1f} ms, "
                f"min={np.min(e2e):.1f}, max={np.max(e2e):.1f} ({1000 / np.median(e2e):.1f} Hz)"
            )
            if not args.flat_e2e:
                print(f"  Data Processing: {np.median(data['data_processing']):.2f} ms (median)")
            if not args.flat_e2e:
                print(f"  Backbone:        {np.median(data['backbone']):.2f} ms (median)")
            if not args.flat_e2e:
                print(f"  Action Head:     {np.median(data['action_head']):.2f} ms (median)")

        print("\n" + "=" * 100)

    if policy_trt is not None:
        from trt.trt_model_forward import close_tensorrt_engines

        close_tensorrt_engines(policy_trt)


if __name__ == "__main__":
    config = tyro.cli(BenchmarkConfig)
    main(config)
