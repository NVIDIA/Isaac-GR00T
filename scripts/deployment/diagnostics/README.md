# LIBERO-10 benchmark validation

[The RTX 3090 Ti report](https://github.com/NVIDIA/Isaac-GR00T/pull/842#issuecomment-7798001229)
concerned marker-off action-head timing on revision `0014175`. We did not rerun that GPU.
The candidate rejects that configuration before model loading. This guard leaves the
original replay behavior and its cause unresolved.

![Observed outcomes by GPU and validation stage](validation.svg)

## Scope of the evidence

The historical measurements used candidate `5f8b402` (tree
`9d60e0502c2bf40464844529dcc57bb198aba5d9`) with external diagnostic wrappers.
The later SXM4 and laptop probes used that tree plus the isolated batch and diagnostic
patch (SHA-256 `acc38c63d564e51e848b75d7d4420fa2372fc7ddaee4609670b405b0b84a164b`).
The committed diagnostic includes additional CPU-tested field and shape checks.
The historical measurements and SXM4 control predate these checks.
The PCIe retest below used the committed checks at `681eb09`.

All candidate cases below used BF16, batch one, seed 42, PyTorch 2.9.0+cu128 and
`TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1` at launch. DiT used marker off.
Expanded targets used marker on for both sides of each pair. The elementwise
gate was `abs(compiled - eager) <= 0.01 + 0.01 * abs(eager)` on finite values.
A and B are episode 0 observations 0 and 10. Diagnostics reused fixed noise.

| Device | Observation | Limit |
| --- | --- | --- |
| A100 40 GB SXM4 | DiT passed final parity at 2 and 4 steps. | Partial compile evidence. No benchmark. |
| A100 80 GB PCIe | All six first-observation cases passed. Five of six independent sequence cases passed. Four-step DiT had 1/5,280 raw elements outside tolerance on A and repeated A, maximum absolute error 0.03125. Decoded actions passed. Retained A was unchanged after B. | Original signed value and index were lost. The sequence reused the eager model for compilation. |
| A100 80 GB SXM4 | Four-step DiT passed raw and decoded A → A → B → A on the reloaded compiled policy. Maximum final A error 0.015625. Feature hashes matched. Independent trace showed four graph launches. | Decoder intermediates for A had 0, 0, 1 and 6 elements over the same diagnostic threshold by step. These tensors were [1,41,132] before slicing and integration. Final actions were [1,40,132]. This control cannot resolve the PCIe failure. |
| RTX 4060 Laptop | Two-step DiT + I/O passed. The encoder produced [1,40,1536]. Concatenation produced a distinct [1,41,1536] tensor with unchanged address and hash across the marker and at DiT entry. | Additional snapshots synchronized the device. An independent trace counted six launches in total. Ownership by an individual module remains uncertain. |

## Four-step DiT retest on A100 80 GB PCIe

At `681eb09` the reloaded compiled policy failed the final raw gate before
compiled timing. All three calls on A in the A, A, B, A sequence had the
same single outlier among 5,280 values. At zero-based index `[0, 25, 77]`
eager returned -2.109375 and compiled returned -2.140625. The absolute error
was 0.03125 against an allowed 0.03109375. B and all decoded comparisons
passed. The retained A output was unchanged after B.

This retest recorded one FX graph cache miss. The failure stopped the run
before the replay trace. The earlier PCIe run did not retain its failing index,
so the two failures cannot be matched element by element. Subsequent Modal
allocations returned SXM4 and stopped before model loading. The cause remains
open. The SXM4 decoder differences above were intermediate values.

## Candidate timing

[Aggregate latency in milliseconds](latency.csv) covers L40S, H100 80 GB HBM3 and
RTX PRO 6000 Blackwell Server Edition. Each row pairs one compiled target with its
own eager baseline. On one allocation per GPU the target order rotated across
three fresh processes per pair, always eager first. Four steps preceded two.
Each backend warmed up 10 times and measured 20 synchronized local policy calls
on A including preprocessing and decoding. The pooled p50 and p95 use linear
interpolation across 60 samples per backend. Slash-separated entries are per-process
medians. The Inductor cache was shared and the AOTAutograd cache was disabled.
Model load, initial compilation, diagnostic callbacks and profiler runs were outside
the sampled interval. Sequence checks passed in all 54 paired cases. Counters did
not rule out recompilation during timing. No A100 latency, base-versus-head speedup
or consistent advantage for either expanded target is established.

## Developer checks

Use the LIBERO checkpoint and dataset paths in `MODEL` and `DATA`. The first command
must reject the missing marker. The second requires a fresh JSONL path and an
episode with at least eleven observations.

```bash
export TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1 TORCHINDUCTOR_AUTOGRAD_CACHE=0
export GR00T_COMPILE_TARGET=action_head GR00T_DENOISING_STEPS=4
args=(--model-path "$MODEL" --dataset-path "$DATA" --embodiment-tag libero_sim
      --flat-e2e --use-trajectory --batch-size 1 --warmup 10 --seed 42
      --num-iterations 1 --parity-atol 0.01 --parity-rtol 0.01)
GR00T_CUDAGRAPH_STEP=0 python -m scripts.deployment.benchmark_inference "${args[@]}"
GR00T_CUDAGRAPH_STEP=1 GR842_RECORD=sequence.jsonl \
  python -m scripts.deployment.diagnostics.sequence_diagnostic "${args[@]}"
```

Both `dit_plus_io` and `action_head` require a callable marker and explicit finite
nonnegative tolerances. DiT accepts marker off. Invalid batch requests fail before
loading. The optional diagnostic routes warmup and measured calls to A. It checks
raw and decoded outputs, processed input hashes, repeatability, live A after B
and FX cache activity after compiled warmup. Failures block compiled samples.
A cache event alone cannot establish replay. Use a fresh process per case and
a separate trace for replay. Discard timings from diagnostic runs.
