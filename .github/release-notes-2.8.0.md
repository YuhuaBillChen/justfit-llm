# JustFit 2.8.0

**Half a million tokens of context on a 24 GB Mac.** JustFit 2.8.0 serves
Inkling 2 Mini, with vision, as the default model on Macs with 24 GB or more.
Draft trees now also cover batched, sampled and JSON-schema requests.

    python3 -m venv ~/.justfit && ~/.justfit/bin/pip install justfit-llm==2.8.0
    ~/.justfit/bin/justfit serve

## What's new since 2.7.0
- Inkling 2 Mini is the default model on Macs with 24 GB or more. `justfit serve`
  downloads the IQ4_NL GGUF (`ggml-org/Inkling-2-Mini-GGUF`), the DFlash2
  draft (`incoai/Inkling-2-Mini-DFlash2`) and the vision tower from the MLX
  checkpoint, all pinned to fixed revisions. The first download is about
  20.6 GB.
- Draft model: DFlash2 by default. DSpark, the multi-token head published
  with the model, is the fallback:
  `justfit serve --draft-model thinkingmachines/Inkling-2-Mini`.
- Vision: images and PDFs as in 2.7; Inkling encodes images on the GPU.
- Default context: 491,505 tokens (about half a million) on Macs with 24 GB or
  more. On a 24 GB Mac the full context only fits with the display asleep and
  Apple Intelligence off; otherwise use a lower `--max-context` (see the
  README).
- Draft trees for Inkling: several requests decode with their trees verified
  in one batch, and trees also serve sampled requests and JSON-schema
  constrained output: four ~8K requests decode at 78 / 106 / 75 tok/s in
  total on M4 Pro / M5 Pro / M6, against 59 / 68 / 48 for one.
- `thinking_budget` caps the number of thinking tokens; an explicit
  `"thinking_budget": 0` answers without a thinking message.
- Thinking stays out of the answer text on every API: it goes to
  `reasoning_content` (Chat Completions), `thinking` (Ollama), or its own
  reasoning item or thinking block (Responses, Anthropic Messages), in order.
- Back to Qwen3.8-27B: `justfit serve --model mlx-community/Qwen3.8-27B-4bit`
  serves it as in 2.7.0, and `--model inkling` returns to Inkling 2 Mini.
  16 GB Macs (`--node m6-16`) keep Bonsai 2; Inkling needs a 24 GB Mac.
- Fixes: a first start from the Hub could stop with "invalid resolved model
  record"; `--offline` now starts from an installed Inkling 2 Mini; the
  tokenizer derived from the GGUF now matches Inkling's
  published tokenizer.json, so words such as `kwargs` and some Japanese and
  German words tokenize as the model was trained.

Binaries are signed with a Developer ID; they are not notarized.

Thanks to incoai for the DFlash2 draft model
([`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2),
Apache-2.0).

## Measured
Inkling 2 Mini, shipped presets, macOS 27.2.1 (26B131); protocol and all rows
in docs/RESULTS.md:

| | M4 Pro 24 GB | M5 Pro 24 GB | M6 32 GB¹ |
| --- | ---: | ---: | ---: |
| Decode, one request, 1K / 16K prompt (tok/s) | 82 / 73 | 101 / 85 | 61 / 51 |
| Prefill, 1K / 16K prompt (tok/s) | 535 / 549 | 1,040 / 1,155 | 784 / 829 |
| Time to first token, 1K / 16K prompt | 2.5 s / 40 s | 1.3 s / 19 s | 1.7 s / 27 s |
| Decode, 1 / 2 / 4 requests at 8K (tok/s, total) | 59 / 70 / 78 | 68 / 87 / 106 | 48 / 59 / 75 |
| Decode, chat with tools and history, temperature 1 (tok/s) | 40 | 47 | 32 |
| Peak memory, 2 requests at 8K | 18.2 GiB | 18.2 GiB | 18.1 GiB |
| 16K prefill / decode vs 2.7.0 | 2.9× / 1.6× | 2.3× / 1.5× | 1.8× / 1.5× |

¹ With 8 GB locked so it behaves like a 24 GB Mac.

The first three rows are SPEED-Bench: greedy, 512 output tokens. Everyday chat
is slower than that. At temperature 1, with tool definitions and a long
history, the draft guesses right less often. 2.7.0 served Qwen3.8-27B by
default, so the last row compares the two default models, not one model.

Quality: on five task suites the release path (DFlash2) made no more wrong
answers than the DSpark fallback on any of the three Macs (0 wrong on either),
and its prefill path stays within +0.006 KL of the baseline.

## Validated
macOS 27.2.1 on M4 Pro (24 GB), M5 Pro (24 GB) and M6 (32 GB, 8 GB locked
to act as a 24 GB Mac); 16 GB measured on M6 with 16 GB locked:
- Fresh wheel install from an empty home (M6): the 20.6 GB first download,
  ready in about 10 minutes, 491,505 tokens of context; text, an image, a PDF,
  JSON-schema output and `"thinking_budget": 0` correct; a restart with
  `--offline` ready in 78 s.
- 16 GB: `justfit serve --node m6-16` from an empty home was ready in about
  5.5 minutes with 221,169 tokens of context; text, an image, a PDF and
  JSON-schema output correct.
- Long context: the full 491,505-token context completed on the 24 GB M5 Pro
  (first token at 1,294 s) and on M6 with 8 GB locked (1,840 s). On the 24 GB
  M4 Pro MacBook, a 491,505-token prompt reached about 459K tokens before our
  stop-loss guard stopped it; see the README.
- Two and four simultaneous ~8K requests on all three Macs.

## Known limits
- With an explicit `"thinking_budget": 0`, Inkling sometimes thinks again after
  answering and then starts a second answer. The response ends before the
  second answer (`finish_reason: stop`); the first answer is complete, and the
  extra thinking shows up as reasoning. With tools, a tool call after that
  thinking still goes through.
- `:instant` model names may still think briefly before answering on
  Inkling 2 Mini; `"thinking_budget": 0` does not.
- With a positive `thinking_budget`, Inkling occasionally starts thinking
  again after the budget closes its thinking; this will be fixed in 2.8.1.
- On a 24 GB Mac, several long (~40K-token) conversations in turn can evict
  each other's cached prompts; returning to one re-reads its prompt (time to
  first token up to tens of seconds). Answers are unaffected; a gentler
  eviction order is planned for 2.8.1.
- On a 24 GB Mac the full context only fits with the display asleep and Apple
  Intelligence off; see the README.
- If the engine stops while a request is in progress, the client receives an
  empty response instead of an error; this will be fixed in 2.8.1.
