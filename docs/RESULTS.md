# Results and measurement protocols

These are whole-system observations from the JustFit v2 research record, not an all-workload speed guarantee. The manuscript remains under author review. This page publishes the figure inputs and the scope needed to interpret them.

## JustFit 2.8.0: Inkling 2 Mini

These rows are the source of the Performance table in the README and the
Measured table in the 2.8.0 release notes. Every number is measured; none is
estimated.

**Setup.** The 2.8.0 engine and Metal library as released, the release
frontend and the shipped presets (the frontend and preset changes made during
release testing do not touch the decode, prefill or scoring path). Inkling 2
Mini IQ4_NL (`ggml-org/Inkling-2-Mini-GGUF`), DFlash2 draft, draft trees on,
TQ4 KV, 22,015 MiB budget, macOS 27.2.1 (26B131). M4 Pro and M5 Pro have
physical 24 GB; M6 has physical 32 GB with an 8 GB locked reservation, which
approximates but does not reproduce a 24 GB Mac. Wired memory is machine-wide
(on M6 it includes the 8 GB lock).

| | M4 Pro 24 GB | M5 Pro 24 GB | M6 32 GB (8 GB locked) |
|---|---|---|---|
| Default context (auto), tokens | 491,505; full fill reached ~459K tokens, see below | 491,505; full fill completed, first token at 1,294 s | 491,505; full fill completed, first token at 1,840 s |
| Peak footprint / wired, full-context fill | 20.93 / 22.37 GiB (up to the stop) | 21.28 / 22.41 GiB | 21.23 / 30.46 GiB |
| Peak footprint / wired, 2 concurrent ~8K requests | 18.22 / 19.15 GiB | 18.20 / 18.97 GiB | 18.14 / 27.10 GiB |
| Peak footprint / wired, 4 concurrent ~8K requests | 18.52 / 19.46 GiB | 18.50 / 19.27 GiB | 18.45 / 27.37 GiB |
| TTFT, 1K / 16K prompt (SPEED-Bench median) | 2.54 / 40.31 s | 1.32 / 19.17 s | 1.73 / 26.63 s |
| Decode, greedy ~8K prompt, 1 / 2 / 4 concurrent (tok/s, aggregate) | 59.38 / 69.47 / 77.97 | 68.18 / 86.93 / 105.81 | 47.92 / 58.89 / 74.64 |
| Decode, T=1 sampled single request with tools and history | 40.03 | 47.1 | 31.92 |
| Decode, structured output copying given text, T=1: JSON schema / strict tools / tool_choice required¹ | 91.5 / 80.0 / 80.1 | 109.3 / 95.9 / 96.4 | 71.8 / 69.0 / 68.8 |
| SPEED-Bench 1K prefill tok/s, 2.8.0 vs 2.7.0² | 535.4 vs 138.5 (3.66×) | 1039.7 vs 478.8 (2.21×) | 783.7 vs 371.7 (2.05×) |
| SPEED-Bench 1K decode tok/s, 2.8.0 vs 2.7.0² | 82.2 vs 54.7 (1.51×) | 100.8 vs 67.2 (1.63×) | 61.4 vs 42.3 (1.50×) |
| SPEED-Bench 16K prefill tok/s, 2.8.0 vs 2.7.0² | 549.5 vs 191.6 (2.91×) | 1155.0 vs 505.2 (2.28×) | 828.6 vs 448.7 (1.83×) |
| SPEED-Bench 16K decode tok/s, 2.8.0 vs 2.7.0² | 72.8 vs 49.1 (1.59×) | 84.9 vs 58.5 (1.51×) | 51.3 vs 39.0 (1.45×) |
| Five task suites, paired (release DFlash2 vs DSpark fallback)³ | 59/60 vs 58/60, 0 wrong | 58/60 vs 59/60, 0 wrong | 59/60 vs 60/60, 0 wrong |
| KL increase, release prefill path over the baseline path (95% upper; gate +0.01)⁴ | +0.00077 | +0.00073 | +0.00556 |
| Vision (8K image beside a 22K-token prompt) | pass | pass | pass |

¹ The output copies functions from a ~8K-token source file given in the
prompt, so draft acceptance is high; these rates are above general
constrained output.
² SPEED-Bench (`throughput_1k` / `throughput_16k`), the same tasks and
settings as the 16K section below, on each release's default model: Inkling 2
Mini in 2.8.0, Qwen3.8-27B in 2.7.0. Medians; the ratio is the paired
geometric mean. The two models and tokenizers differ, so this compares what
each release serves by default, not one model's speed.
³ The same five suites on the release draft (DFlash2) and the fallback
(DSpark), same build. The gate passes when no suite has more wrong answers on
the release arm and the release arm has at most one more length-capped item
over all suites; a length-capped item is an answer still running at
max_tokens, not a wrong answer.
⁴ 20 frozen prefixes, 1,024 teacher-forced positions each, the same IQ4_NL
weights in every arm. Reference: BF16 KV cache on the baseline path (512-row
prefill chunks). Baseline: TQ4 KV on the baseline path. Release: TQ4 KV on the
release path (1,024-row chunks and the release prefill kernels). Statistic:
mean KL(reference‖release) − KL(reference‖baseline), per-prefix bootstrap
(200,000 draws); the gate passes when the 95% upper bound is at most +0.01.

**Long context on 24 GB.** M5 Pro (no display): the full 491,505-token prompt
completed. M4 Pro MacBook (release configuration, empty cache directory,
vision on, display asleep, Apple Intelligence off): the prompt filled 14,336
of 15,360 KV pages (about 459K tokens) in 2,230 s before our safety stop at
the kernel wire limit (24.52e9 B) minus 0.5 GiB ended it, so no 491,505-token
request was completed on this machine. Wired memory grew by about 271 KB per
page, so a complete fill extrapolates to about 24.07–24.2e9 B: below the
kernel limit, above our safety line. With Apple Intelligence on, its
background inference adds about 1.6 GB of wired memory for a few seconds at a
time.

**Cache eviction on 24 GB.** On the M4 Pro, with several ~40K-token prompts in
turn, the engine's memory-pressure reclaim evicted cached prompt states (25
evictions, 3 lost-state misses; none on M5 Pro or M6 with the same requests),
so returning to a conversation re-reads its own part (time to first token up
to tens of seconds). Outputs were unaffected and no request failed.

**Scope.** Inkling 2 Mini and Qwen3.8-27B are different models; the 2.8.0
rows are not compared with the Qwen3.8-27B rows below except through the
SPEED-Bench lines above.

## Fixed-output 16K speed

Eight code tasks are fixed in source order from the low-entropy block of [NVIDIA SPEED-Bench](https://huggingface.co/datasets/nvidia/SPEED-Bench), `throughput_16k/test`, before inspecting outputs. Each request generates 512 tokens with greedy sampling, medium thinking, EOS/custom stops disabled and zero prompt-cache hits. Actual inputs span 17,053–18,253 tokens. Values below are medians over the task cohort.

PP is input tokens divided by client TTFT. TG uses the 511 inter-token intervals after the first generated token. Fixed output length equalizes token work, not trajectories or task quality. Preserved historical mlx-vlm/v1 use MXFP4 and MTP; upstream Splash/v2 use packed Q4 and DFlash. The historical mlx-vlm snapshot is not a claim about current upstream performance.

| Device | System | Prefill (tok/s) | Decode (tok/s) |
| --- | --- | ---: | ---: |
| M4 Pro | mlx-vlm (historical) | 123.1 | 13.3 |
| M4 Pro | JustFit v1 | 120.9 | 19.4 |
| M4 Pro | Splash 1.3.0 | 128.6 | 51.0 |
| M4 Pro | JustFit v2 | 140.4 | 46.5 |
| M4 Pro | JustFit 2.6.0 | 133.9 (−4.6%) | 48.3 (+3.8%) |
| M5 Pro | mlx-vlm (historical) | 345.6 | 14.5 |
| M5 Pro | JustFit v1 | 338.2 | 22.5 |
| M5 Pro | Splash 1.3.0 | 403.7 | 57.6 |
| M5 Pro | JustFit v2 | 479.6 | 55.5 |
| M5 Pro | JustFit 2.6.0 | 511.5 (+6.7%) | 59.5 (+7.3%) |
| M6 | mlx-vlm (historical) | 277.1 | 8.2 |
| M6 | JustFit v1 | 273.5 | 18.1 |
| M6 | Splash 1.3.0 | 307.2 | 36.9 |
| M6 | JustFit v2 | 449.1 | 36.1 |
| M6 | JustFit 2.6.0 | 457.5 (+1.9%) | 38.5 (+6.6%) |

JustFit 2.6.0 rows use the same eight tasks and settings with draft trees on (shipped presets), two repeats each, on macOS 27.2.1 with the `mlx-community/Qwen3.8-27B-4bit` checkpoint and a 22,015 MiB budget; percentages are against the v2 row of the same device. The M4 Pro 2.6.0 run had a browser open.

The displayed v2 cohort is refreshed against the preceding runtime using alternating paired tasks: 24 paired outputs agree across the three devices and median PP/TG changes are within 1%. These speed checks use a 21,631 MiB native allocation setting. A one-prompt check at 22,015 MiB is not a replacement speed distribution. M4 Pro's upstream Splash arm uses a 1 GiB host reserve after startup failures at the original default; M5 Pro/M6 retain 2 GiB upstream reserves. Early trials partly overlapped dependency/asset preparation. These are not controlled background-I/O or single-factor ablations.

## Retained-context bounds

K means 1,024 positions. A tested bound establishes successful execution at that point, not a searched maximum or long-context answer quality.

| System | B1 tested positions | B2 aggregate page capacity | Meaning |
| --- | ---: | ---: | --- |
| mlx-vlm (historical) | 30K | — | TQ4 KV and MTP. M4 Pro service workload: 14,336 input tokens with a 1080p image plus 16,384 output tokens, APC on. A separate text-only run with APC off completes 65,472 + 64. Not a searched maximum. |
| JustFit v1 | 256K | 320K | Ordered warm prefixes; concurrent autoregressive decoding. |
| Splash 1.3.0 | 73,721 (about 72K) | — | M4 Pro memory-planner maximum (INT8 KV, 21,400 MiB limit, 1 GiB headroom); not a completed 72K request. |
| JustFit v2 | 256K | 320K | Warm prefixes; resident speculative draft during concurrent decoding. |

V1 B2 uses `(160K + 16K) + (128K + 16K)` with a 21,000 MiB process-group guard; its final simultaneous logical sample is 327,677 positions, while page high-water reaches 327,680. V2 B2 uses `(128K + 32K) × 2`, a 22,015 MiB native budget and demand-allocated persistence staging. Initialization, guards and output shapes differ. Neither is a cold 320K or single-request 320K claim. Historical B1 and stock/mlx tests retain their own protocols.

M4 Pro and M5 Pro have physical 24 GiB. M6 has physical 32 GiB; only the final v1/v2 B2 capacity tests hold an independently checked 8 GiB locked reservation. That approximates available RAM, including compression/swap in the remainder; it does not reproduce all behavior of a physical 24 GiB machine. M6's speed runs use physical 32 GiB. Device-specific A8/CPU/ANE/lookup profiles also differ, so the rows do not rank chip generations.

## What the comparison supports

- Both JustFit generations retain a tested 320K B2 page capacity; v2 does so with its speculative draft resident.
- At 16K, v2 median decode is approximately 2.0–2.5× v1 across these complete stacks. Their different weights/decoders prevent attributing that ratio to any individual feature.
- Relative to Splash, v2 median PP changes by +9.2%, +18.8% and +46.2%; TG changes by −8.8%, −3.6% and −2.2%, for M4 Pro, M5 Pro and M6 respectively. These compare cohort medians, not medians of per-task percentage changes.
- Quality subsets, historical development progression and final installation checks answer separate questions. No broad quality-equivalence claim follows from equal generated lengths or passing installation tests.

[Figure input CSV](system-comparison.csv) · [Preview installation validation](PREVIEW_VALIDATION.json) · [Configuration](CONFIGURATION.md)
