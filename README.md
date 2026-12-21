# Glimmer 1.5 30B INT4 — HIP/gfx1100 port

A single-GPU ROCm/HIP port of the Glimmer 1.5 (Muse Glimmer 30B) packed-INT4
inference runtime for RDNA 3 (`gfx1100`, tested on a 24 GB RX 7900 XTX).
It loads the **official Meta packed-INT4 weights** directly — no GGUF
requantization — runs the DFlash-2 assistant with speculative verification,
and keeps a bit-exact logit contract against the original sm86 reference.

The project includes a standalone C++20 runner, graph-captured decode,
WMMA-based A8/BF16 kernels, an OpenAI-compatible local chat HTTP frontend,
and parity/regression tests.

> **Project status:** correctness-focused HIP/gfx1100 reference port. The
> code is implemented and tested for the single-GPU path; the multi-GPU and CUDA
> branches inherited from the upstream reference are not validated here. Active
> performance development is currently paused: for the fastest Muse-Glimmer-1.5
> INT4 serving on an RX 7900 XTX, including long-context, vision, prompt caching
> and checkpointing, use [Citri for Muse Glimmer 1.5 on RX 7900 XTX](https://github.com/kazuho/citri-museglimmer15-rx7900xtx).
> This repository remains useful when you need the original official
> packed-INT4 safetensors path, the compact HIP/C++ implementation, or a base
> for further work (for example a gfx906/MI50 port). Model weights are not
> included here.

### Local Citri comparison

In our local matched check on the same RX 7900 XTX (stock settings, identical
prompts, greedy low-reasoning requests), Citri was faster in decode and prefill,
with the gap growing at long context. Short results are medians of 3 runs with
4,096-token context; the long row is one 58,831-token prompt at 65,536-token
context. This port used the official packed-INT4 safetensors; Citri used the
official Meta INT4 GGUF. These measurements compare different engines and are
not a general benchmark:

| Workload | This port | Citri |
| --- | ---: | ---: |
| Decode prose, 256 new tokens | 44.4 tok/s | 81.4 tok/s |
| Decode code, 256 new tokens | 117.4 tok/s | 175.1 tok/s |
| Prefill, 1,544-token prompt | 963 tok/s | 1,097 tok/s |
| Prefill, 58,831-token prompt | 482 tok/s | 1,245 tok/s |
| Decode, 58,831-token prompt | 66.7 tok/s | 145.2 tok/s |

## Measured performance

Stock RX 7900 XTX (24 GB), greedy, official packed-INT4 weights, measured
2026-12-20 with the model files evicted from the OS page cache before each run
(the benchmark harness itself is not part of this repository):

- Decode, 64-token prompt panel (64 new tokens): median **~41.5 ms per decode
  round**, **~152 tok/s**
- Decode, 25-token prompt generating 512 tokens: **~42.4 ms per round**, **~131
  tok/s** (`tau` ≈ 5.55 accepted draft tokens per round)
- Prefill, 684-token prompt: **~0.687 s**, **~996 tok/s**
- Prefill, 1181-token prompt: **~1.20 s**, **~981 tok/s**

Numbers depend on prompt, context, clock/power state, and system configuration;
use `tests/logit_gate.py` and the included regression tests for correctness.

### Matched comparison card (vs llama.cpp)

![Glimmer 1.5 30B INT4 benchmark card: decode prose/code and prefill vs llama.cpp](assets/benchmark-tile.png)

This card is a separate, matched A/B run on stock clocks: greedy, low reasoning,
prefix cache disabled, same prompts/token caps/chat template for both engines,
median of 3 runs. Decode is capped at 256 new tokens; prefill uses a 1,543-token
prompt. Measured medians (this port → llama.cpp):

- Decode prose: **45.9 → 63.2 tok/s**
- Decode code: **101.7 → 106.8 tok/s** (within run spread)
- Prefill: **964 → 1,041 tok/s**

Both engines run speculative decoding with drafters enabled for the decode
measurements (prefill is not drafted). Our side is commit `602650b`, official
packed-INT4 target + DFlash-2 drafter, ROCm 10.2 / HIP 7.16.0. The llama.cpp
side is build 16 (`8f3abef`) with the requantized `UD-Q4_K_XL` GGUF plus a
`Q4_K_M` DFlash drafter (`n=7`, `-b 4096 -ub 2048 -fa on`).
Because the requests include low-effort reasoning tokens and llama.cpp uses a
different weight format, this matched A/B is not directly comparable to the
raw-panel figures above.

## Requirements

- Linux with ROCm/HIP (`hipcc`) supporting `gfx1100`; tested with the system
  ROCm toolchain under `/opt/rocm`
- CMake ≥ 3.20, a C++20 host compiler, OpenSSL development headers, OpenMP
- 24 GB GPU memory: the target weights (~16.0 GB packed) plus the DFlash-2
  assistant (~1.75 GB) are kept resident; close other GPU clients while running
- Python 3 for the HTTP frontend and logit gate: `requirements.txt`
  (`numpy`, `jinja2`, `tokenizers`)

## Model files

Model weights are **not** distributed here. Obtain a compatible Muse-Glimmer
1.5 30B INT4 checkpoint and arrange it as:

```text
MODEL_ROOT/
  packed-int4/
    config.json
    model.safetensors.index.json
    model-00001-of-00004.safetensors
    ...
    packed_quant_config.json
    qat_quantization_spec.json
    tokenizer.json
    tokenizer_config.json
    chat_template.jinja
  packed-int4-assistant/
    config.json
    model.safetensors
    model.safetensors.index.json
    packed_quant_config.json
```

`glimmer/weights/pins.inc` records the expected file names, sizes and SHA-256
prefixes for the pinned `Muse-Glimmer-1.5-30B-INT4` target and assistant
checkpoints. The loader verifies weights on startup and packs them for the
gfx1100 kernels.

## Build

```sh
cmake -S . -B build \
  -DGLIMMER_HIP=ON \
  -DGLIMMER_CUDA=OFF \
  -DHIP_ARCH=gfx1100 \
  -DMODELS=/path/to/MODEL_ROOT
cmake --build build -j"$(nproc)"
```

`-DMODELS` is optional; it enables the model-weight test and sets the model
root used by CTest. Without it, CMake uses `$GLIMMER_MODEL_ROOT`, or
`~/models/Muse-Glimmer-1.5-30B-INT4` as a fallback. Add model files only after
building if you do not want the model-dependent test registered.

Artifacts:

- `build/glimmer_runner` — standalone runner (plan and resident stdio modes)
- `build/glimmer_probe`, `build/tp_probe` — device/topology probes
- `build/test_block_*` — synthetic, attention, and model parity tests

The HIP build currently targets gfx1100 (`--offload-arch=gfx1100`); the source
contains gfx11-family feature gates, but only gfx1100 hardware was tested.

## Run

### Plan mode

Each plan line is `topology mode precision wire max_tokens token_file`; the
token file is a flat JSON array of token IDs. Example:

```sh
printf '1 graph a8 fp32 64 /path/to/tokens.json\n' >/tmp/plan.txt
build/glimmer_runner /path/to/MODEL_ROOT /tmp/plan.txt
```

`graph` captures one decode round on the device; `serial` decodes one token at
a time. See [`runner/README.md`](runner/README.md) for the plan-mode and
resident-protocol details.

### Resident stdio runner

```sh
build/glimmer_runner /path/to/MODEL_ROOT --serve-stdio --gpus 1 --capacity 12288
```

The runner prints one JSON `ready` line, then accepts JSON requests on stdin
and returns JSON responses (including timing statistics). `--capacity` sets the
context budget; 12288 tokens is the default.

### Chat and local HTTP API

```sh
# interactive chat in the terminal
python3 glimmer_serve.py chat \
  --model-dir /path/to/MODEL_ROOT \
  --runner build/glimmer_runner

# OpenAI-compatible local server (default 127.0.0.1:18000)
python3 glimmer_serve.py serve \
  --model-dir /path/to/MODEL_ROOT \
  --runner build/glimmer_runner \
  --host 127.0.0.1 --port 18000
```

Endpoints:

- `GET /health` — runner liveness
- `GET /v1/models` — lists the local `muse-glimmer` model
- `POST /v1/chat/completions` — chat completions, streaming SSE and
  non-streaming JSON

The frontend formats native Glimmer messages, reasoning-effort levels, ATEM
tool calls, stop strings, `reasoning_content`, and prompt caching. Requests are
serialized (one active completion at a time). The server has no authentication
and binds to localhost by default; do not expose it to untrusted networks.

## HTTP API

Request example:

```sh
curl -s http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":64,"temperature":0}'
```

Supported request fields include the OpenAI-style `messages`, `max_tokens` /
`max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`,
`stop`, `stream`, `stream_options.include_usage`, tool definitions/tool choice,
and reasoning-effort controls handled by the frontend. Response timing fields
(`timings.tok_s`, `timings.prefill_ms`, `usage.prompt_tokens_details.cached_tokens`,
etc.) are included for local diagnostics. See `glimmer_serve.py` and
`glimmer_protocol.py` for the exact accepted schema.

## Tests

```sh
# all registered CTest cases (model-weight test auto-skips if MODEL_ROOT is absent)
ctest --test-dir build --output-on-failure

# frontend formatting tests against an official model tokenizer/template
python3 tests/test_frontend.py /path/to/MODEL_ROOT

# logit contract: 3 fixed prompts, 202048-wide first-token FP32 logits
python3 tests/logit_gate.py check \
  --runner build/glimmer_runner \
  --model /path/to/MODEL_ROOT \
  --baseline tests/baselines/logit_gate_v2.npz
```

The gate checks top-1/top-16 logits and generated token streams against
`tests/baselines/logit_gate_v2.npz`. To generate a baseline for a different
checkpoint, run `tests/logit_gate.py record` with the same arguments plus
`--baseline new.npz` (see `tests/logit_gate.py --help`).

Optional live-server tests (start the HTTP frontend first):

```sh
GLIMMER_TEST_URL=http://127.0.0.1:18000 python3 tests/test_serve_e2e.py
```

## Layout

- `glimmer/kernels/linear.cu` — packed-INT4 W4A8/W4A16 linear kernels, WMMA
  i8/BF16 paths, SwiGLU, quarters/split reductions, head epilogues
- `glimmer/kernels/attn_wmma.cuh`, `attn_sm86.cu`, `attn_tile.cuh` — WMMA
  attention and scalar fallback
- `glimmer/target/`, `glimmer/draft/`, `glimmer/selector/` — target engine,
  DFlash-2 draft, speculative commit and top-k selection
- `glimmer/weights/` — verified packed-INT4 loader, loader pins and pack layout
- `glimmer/runtime/`, `glimmer/prefill/`, `glimmer/tp/` — graph runtime,
  wide prefill adapter and transport stubs
- `runner/` — standalone runner and request/control protocol
- `glimmer_serve.py`, `glimmer_protocol.py` — Python chat frontend/protocol
- `tests/` — synthetic and model parity tests, attention tests, logit gate and
  baseline; `tests/parity/` holds HIP-compatible CPU references

## Numerical contract

The target and draft kernels reproduce the sm86 reference arithmetic order:
W4A8 nibbles are expanded as integer values, group terms are accumulated in the
documented order, and SwiGLU/quantization rounding matches the reference
formula (`((q + offset) * scale)` with FP16 per-group scale/offset). The
included `logit_gate_v2` passes with `max_abs = 0` and identical token IDs on its
three fixed prompts. When changing reduction order, accumulation type, attention
path or quantization, expect the logit gate to catch any change; do not silently
regenerate the baseline.

The sm86 fixture-backed test modes that relied on private reference tensors are
not included. The available tests substitute the verified packed-INT4 model
weights and synthetic inputs instead.

## Known limitations

- Single GPU only in this build (`GLIMMER_SINGLE_GPU=1`); multi-GPU/TP paths
  inherited from the reference are not validated.
- The `GLIMMER_CUDA` CMake branch is legacy reference scaffolding, not the
  supported gfx1100 path.
- 24 GB cards are a tight fit for the 16 GB target plus 1.75 GB assistant; other
  GPU processes must be stopped for large capacities.
- Long-context execution has been smoke-tested by the upstream reference, but
  answer-quality evaluation at very large contexts is not included.
- Speed numbers are stock-clock, single-run-panel measurements and depend on
  prompt shape, draft acceptance, and GPU state.

## Attribution and license

This repository is a HIP/gfx1100 adaptation of the Glimmer 1.5 sm86 reference
implementation by **Alesha (`alesha-pro`)** in
[`alesha-pro/Strata`](https://github.com/alesha-pro/Strata), branch
**`muse-glimmer15-sm86`**, reference commit
**`3ab42c3f42caae9b621348fddaffc254471c1150`** (2026-12-19, directory
`engine/src/glimmer15/`), with additional kernel ports, numerical parity
tests, performance work, and a standalone runner/frontend. **The idea and
reference implementation for running Meta's official packed-INT4 weights
directly came from Alesha's work**; this port began by reviewing that
implementation to decide what could be adopted for gfx1100. See
[`PROVENANCE.md`](PROVENANCE.md) for the detailed origin matrix.

It is distributed under the MIT License; see [`LICENSE`](LICENSE). The original
implementation's copyright and license notices are retained, and third-party
components (nlohmann/json, MIT) remain in `third_party/`.

Muse Glimmer model weights are governed by their own license and are not
included here.


## Authorship and AI assistance

The original model, architecture and sm86 reference implementation are credited
above. Substantial portions of this HIP/gfx1100 port, its parity tests, benchmark
analysis and repository documentation were written by **ds41 1214**
(`deepseek-v4.1-flash`) operating through **Hermes Agent v0.21.1** (build
2026.9.7, upstream commit `5023da59`, Nous Research) on 2026-12-20/21, under
the direction and control of **Eduard-Lukas**, who specified the work, reviewed
and tested the changes and takes responsibility for the repository. Human
authorship and copyright in the port modifications remain with Eduard-Lukas;
see [`LICENSE`](LICENSE).
