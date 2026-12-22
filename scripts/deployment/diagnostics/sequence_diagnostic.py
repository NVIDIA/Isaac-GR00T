# SPDX-License-Identifier: Apache-2.0
"""Internal single-process diagnostic. Use one fresh JSONL file per CLI invocation."""

import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch


def digest(t):
    return hashlib.sha256(
        t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    ).hexdigest()


def compare(ref, value):
    if ref.shape != value.shape or ref.dtype != value.dtype or not ref.numel():
        raise ValueError("output contract mismatch")
    delta = value.double() - ref.double()
    bound = 0.01 + 0.01 * ref.double().abs()
    bad = (~torch.isfinite(delta) | (delta.abs() > bound)).nonzero()
    row = dict(
        reference_sha=digest(ref),
        value_sha=digest(value),
        shape=list(ref.shape),
        dtype=str(ref.dtype),
        failures=len(bad),
        examples=[],
    )
    for index in bad[:3]:
        j = tuple(index.tolist())
        row["examples"].append(
            dict(
                index=list(j),
                reference=float(ref[j]),
                value=float(value[j]),
                signed=float(delta[j]),
                absolute=float(delta[j].abs()),
                threshold=float(bound[j]),
            )
        )
    return row


def compare_decoded(ref, value):
    """Check field identity and axes before flattening for the numeric gate."""
    if not ref or ref.keys() != value.keys():
        raise ValueError("decoded field mismatch")
    keys = sorted(ref)

    def tensors(mapping):
        return [torch.as_tensor(mapping[k]).float() for k in keys]

    left, right = tensors(ref), tensors(value)
    if any(a.shape != b.shape for a, b in zip(left, right)):
        raise ValueError("decoded shape mismatch")

    def flat(items):
        return torch.cat([v.flatten() for v in items])

    return compare(flat(left), flat(right))


def evidence(counts, launches=None):
    return dict(
        fx_activity=any(counts.get(k, 0) > 0 for k in ("fxgraph_cache_hit", "fxgraph_cache_miss")),
        replay="unknown" if launches is None else "observed" if launches > 0 else "not_observed",
    )


def run(b, args, stream, counts):
    if not (
        args.use_trajectory
        and args.flat_e2e
        and not args.skip_compile
        and args.parity_atol == args.parity_rtol == 0.01
        and args.seed == 42
        and args.batch_size == 1
        and args.warmup == 10
        and not args.trt_engine_path
    ):
        raise ValueError(
            "requires paired flat trajectory, batch 1, seed 42, warmup 10, tolerances .01"
        )
    prepare = b.prepare_model_inputs

    def measured(policy, observation, seed, noise=None):
        entries = {}

        def visit(value, path="inputs"):
            if isinstance(value, torch.Tensor):
                entries[path] = [list(value.shape), str(value.dtype), digest(value)]
            elif hasattr(value, "items"):
                for key, child in value.items():
                    visit(child, f"{path}.{key}")
            elif isinstance(value, (list, tuple)):
                for i, child in enumerate(value):
                    visit(child, f"{path}.{i}")

        def capture(*a, **kw):
            inputs = prepare(*a, **kw)
            visit(inputs)
            return inputs

        with patch.object(b, "prepare_model_inputs", capture):
            result = sample(policy, observation, seed, noise)
        if not entries:
            raise RuntimeError("missing processed tensor evidence")
        return result, hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()

    backend, sample = b.benchmark_backend, b.run_action_head_parity_sample
    state = {}
    context = dict(
        target=os.getenv("GR00T_COMPILE_TARGET", "dit"),
        seed=args.seed,
        marker=os.getenv("GR00T_CUDAGRAPH_STEP", "0"),
        casts=os.getenv("TORCHINDUCTOR_EMULATE_PRECISION_CASTS"),
    )

    def emit(**row):
        # Preserve nonfinite failures as explicit strings in standard JSON.
        def clean(x):
            import math

            if isinstance(x, float) and not math.isfinite(x):
                return str(x)
            if isinstance(x, dict):
                return {k: clean(v) for k, v in x.items()}
            if isinstance(x, list):
                return [clean(v) for v in x]
            return x

        print(json.dumps(clean({**context, **row}), allow_nan=False), file=stream, flush=True)

    def route(policy, observation, *a, **kw):
        if not isinstance(observation, list) or len(observation) < 11:
            raise ValueError("trajectory requires observations 0 and 10")
        state["B"] = observation[10]
        state["active"] = id(policy)
        return backend(policy, observation[0], *a, **kw)

    @torch.inference_mode()
    def check(policy, obs, seed, noise_cpu=None):
        other = state["B"]
        head = policy.model.action_head
        context["steps"] = head.num_inference_timesteps
        images = [[digest(torch.as_tensor(v)) for v in o["video"].values()] for o in (obs, other)]
        if images[0] == images[1]:
            raise RuntimeError("A and B must differ")
        if noise_cpu is None:
            (noise, ref), a_hash = measured(policy, obs, seed)
            (_, second), b_hash = measured(policy, other, seed, noise)
            state.update(
                refs=[ref, second],
                hashes=[a_hash, b_hash],
                initial=counts().copy(),
                noise=digest(noise),
                images=images,
            )
            return noise, ref
        if (
            id(policy) != state["active"]
            or images != state["images"]
            or digest(noise_cpu) != state["noise"]
        ):
            raise RuntimeError("policy, camera or noise mismatch")
        context.update(noise_sha=state["noise"], camera_sha=images)
        held = []
        original = head.get_action_with_features

        def capture(**kwargs):
            out = original(**kwargs)
            v = out["action_pred"]
            held.extend([v, v.detach().clone()])
            return out

        def decode(x, o):
            result = policy.processor.decode_action(
                x.float().numpy(), policy.embodiment_tag, o["state"]
            )
            return result

        ok = True
        for tag, i in (("A", 0), ("A1", 0), ("B", 1), ("A2", 0)):
            o = (obs, other)[i]
            if tag == "A1":
                with patch.object(head, "get_action_with_features", capture):
                    (_, x), fingerprint = measured(policy, o, seed, noise_cpu)
            else:
                (_, x), fingerprint = measured(policy, o, seed, noise_cpu)
            if tag == "A":
                first = x
            ref = state["refs"][i]
            raw = compare(ref, x)
            emit(
                tag=tag,
                raw=raw,
                processed_sha=fingerprint,
                reference_processed_sha=state["hashes"][i],
            )
            ok &= fingerprint == state["hashes"][i]
            decoded = compare_decoded(decode(ref, o), decode(x, o))
            repeat = i == 1 or torch.equal(first, x)
            emit(tag=tag, decoded=decoded, repeat=repeat if not i else None)
            ok &= repeat and not raw["failures"] and not decoded["failures"]
            if tag == "B":
                live = torch.equal(*held)
                emit(retained=live)
                ok &= live
                held.clear()
        current = counts()
        diff = {
            k: current.get(k, 0) - state["initial"].get(k, 0)
            for k in ("fxgraph_cache_hit", "fxgraph_cache_miss")
        }
        proof = evidence(diff)
        ok &= proof["fx_activity"]
        emit(passed=ok, counters=diff, **proof)
        if not ok:
            raise RuntimeError("sequence or FX evidence failed")
        state["checked"] = True
        return noise_cpu, first

    try:
        with (
            patch.object(b, "benchmark_backend", route),
            patch.object(b, "run_action_head_parity_sample", check),
        ):
            b.main(args)
    except Exception as exc:
        emit(aborted=True, exception=type(exc).__name__)
        raise
    if not state.get("checked"):
        raise RuntimeError("missing sequence")


if __name__ == "__main__":
    import scripts.deployment.benchmark_inference as benchmark
    from torch._dynamo.utils import counters
    import tyro

    args = tyro.cli(benchmark.BenchmarkConfig)
    with Path(os.environ["GR842_RECORD"]).open("x", encoding="utf8") as sink:
        run(benchmark, args, sink, lambda: counters["inductor"])
