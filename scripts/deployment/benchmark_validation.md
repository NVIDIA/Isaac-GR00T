# GPU validation for compile boundaries

Do not publish latency from a failed or incomplete correctness run. These tests
use offline observations, not a connected robot. The experimental targets are
benchmark-only; this procedure does not qualify serving, RTC, or robot control.

## 1. Freeze the run

Record the full Git SHA, checkpoint revision/files, dataset or frozen observation
hash, seed, embodiment, dtype, batch, input shapes, and policy denoising steps.
Record the full GPU name, compute capability, VRAM, driver, OS/arch, Python,
Torch/CUDA build, Triton, flash-attn, and container image digest if applicable.
Use the same inputs and precision when comparing eager, DiT, expanded targets, or
base/head. Record requested and effective GPU model; do not substitute models.

For the first regression pass use LIBERO-10, batch 1, seed 42, and the first
observation. For the reporter comparison, the original environment was
RTX 3090 Ti / PyTorch 2.9.0+cu128 / flash-attn 2.8.3. Another Ampere model gives
architecture coverage, not a reproduction on the reported SKU.

## 2. Local real-GPU gates

Use the platform-specific environment from the [deployment guide](README.md).
Check CUDA visibility and imports on the chosen interpreter; a successful image
build or a call to `torch.compile` does not compile the model. Run the entry point
with a real checkpoint and dataset, e.g. the following Bash commands from the repo:

```bash
set -euo pipefail
: "${MODEL:?set to local LIBERO-10 checkpoint}"
: "${DATASET:?set to local LIBERO dataset}"
unset GR00T_NVTX_RANGES GR00T_TORCH_PROFILE GR00T_DENOISING_STEPS GR00T_PARITY
unset GR00T_COMPILE_TARGET GR00T_CUDAGRAPH_STEP
ARGS=(--model-path "$MODEL" --dataset-path "$DATASET" --embodiment-tag libero_sim \
      --seed 42 --warmup 10 --num-iterations 1 --flat-e2e)
python -m scripts.deployment.benchmark_inference "${ARGS[@]}" --skip-compile
python -m scripts.deployment.benchmark_inference "${ARGS[@]}"

: "${ATOL:?set agreed absolute tolerance before the validation run}"
: "${RTOL:?set agreed relative tolerance before the validation run}"
for target in dit_plus_io action_head; do
  if GR00T_COMPILE_TARGET="$target" GR00T_CUDAGRAPH_STEP=0 \
      python -m scripts.deployment.benchmark_inference "${ARGS[@]}" >"marker-off-$target.log" 2>&1; then
    echo "FAIL: $target accepted marker off" >&2; exit 1
  fi
  grep -F "$target requires GR00T_CUDAGRAPH_STEP=1" "marker-off-$target.log"
  GR00T_COMPILE_TARGET="$target" GR00T_CUDAGRAPH_STEP=1 \
    python -m scripts.deployment.benchmark_inference "${ARGS[@]}" \
    --parity-atol "$ATOL" --parity-rtol "$RTOL" | tee "marker-on-$target.log"
  grep -F '"passed": true' "marker-on-$target.log"
done
```

The one timed iteration is a smoke-test artifact, not a performance result.
Also run the explicit tolerance flags for default `dit`; without them `dit`
does not have an enforced numerical gate. Marker-off on the patched commit tests
the guard. To reproduce the original bug, run the original PR SHA separately;
an exception or a measured wrong result is not the same as the new guard rejecting
the request.

| Case | Pass condition |
|---|---|
| Fixed observation, post-warmup | Shape/dtype match; all values finite; every element passes `abs(compiled-eager) <= atol + rtol * abs(eager)`. Set tolerances independently of the candidate error and do not tune them to turn a failure into a pass. |
| CUDA Graph replay | In a separate untimed diagnostic, trace replay scoped to the claimed action-head region after warmup. Marker on, capture, or replay elsewhere is not proof. Record replay as observed / not observed / not measured. |
| A→B→A | Use distinct A/B inputs and fixed noise. Compare each result with its own eager reference. For any consumer that retains device outputs, keep both live A and a detached copy before B; re-read live A after B. Record raw output lifetime separately from decoded-policy output correctness. |
| Steps / TensorRT | Check checkpoint default and one positive nondefault step count held equal in eager/compiled. Engine plus override must reject early. A policy step count is not an engine step count. |
| Scope | Test trajectory/shape changes separately and log recompiles. Add masks, additional embodiments, and RTC on their own contracts before making claims about them. |

The built-in parity gate checks the first observation's raw action-head output
only, not full decoded policy output, replay, or request sequencing.
[PyTorch's CUDA Graph Trees guide](https://docs.pytorch.org/docs/2.9/torch.compiler_cudagraph_trees.html)
describes graph output lifetimes. Run replay/lifetime diagnostics outside
performance experiments. If the local GPU cannot run a required row, record
the specific checkpoint/environment failure and stop before Modal.

## 3. Modal compile smoke, then full benchmark

After the local gates pass, pin the same source in a Modal image and smoke-test
each planned GPU. Start one model at a time: A100-40GB (Ampere), L40S (Ada),
H100! (Hopper, no automatic H200 substitution), and RTX-PRO-6000 (Blackwell).
These are [Modal selectors](https://modal.com/docs/guide/gpu), not tested devices.
Use the same software stack wherever possible; if a GPU needs a different wheel
or driver stack, keep it as a separate result row. Jetson Orin/Thor and DGX
Spark require native validation; cloud dGPU runs do not cover them.

For each GPU, record **environment → real compile/forward → parity → replay
diagnostic → performance** in order. Fix failures on the review branch, then
rerun the local gate and affected cloud rows at the new SHA. On each passing
GPU run three alternating base/head repetitions, 10 warmup + 20 measured
calls each, fixed input, `--flat-e2e`, operator profiler/NVTX disabled. Keep
component-sum, operator trace, cold compile, and trajectory results separate.
Publish median and spread only for the tested SKU/stack. Report OOM, compile
errors or omitted rows as such, not as performance numbers.
