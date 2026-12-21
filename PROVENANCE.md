# Provenance and origin matrix

This file records where the code in this repository came from, what was
inherited from the upstream reference, and which parts are new in this
HIP/gfx1100 port. It supplements `LICENSE` and the attribution section in
`README.md`.

## Primary upstream: Alesha's packed-INT4 sm86 implementation

The primary code origin is **Alesha (`alesha-pro`)**, author of the Glimmer 15
sm86 reference implementation in the Strata project:

- Repository: `https://github.com/alesha-pro/Strata`
- Branch: `muse-glimmer15-sm86`
- Reference commit: `3ab42c3f42caae9b621348fddaffc254471c1150` (2026-12-19)
- Upstream directory: `engine/src/glimmer15/`
- License: MIT (the retained `LICENSE` carries the Strata copyright notice)

**The idea and reference implementation for running Meta's official
packed-INT4 weights directly — loading the original safetensors, verifying
their hashes, and using the packed fractional-INT4 weights without GGUF
requantization — came from Alesha's work.** This repository began as a review
of Alesha's `muse-glimmer15-sm86` implementation to determine what could be
adopted for RDNA 3 / `gfx1100`: the architecture, weight contract, kernel
semantics, runner/serve protocol, and test concepts were retained or ported;
the CUDA-specific kernel implementations were replaced or rewritten for HIP.

## Origin matrix

| Area / paths | Origin | Use in this repository |
|---|---|---|
| Overall Glimmer 15 engine architecture, target/draft graph structure, DFlash-2 draft/commit/selector flow, TP/norm transport interfaces, runner control/request protocol, resident/plan mode and test concepts (`glimmer/runtime`, `target`, `draft`, `selector`, `tp`, `runner/control.*`, `runner/request.*`, `tests/test_*`) | Alesha's sm86 reference, `alesha-pro/Strata` `muse-glimmer15-sm86` @ `3ab42c3…` | Adapted for the single-GPU HIP build; CUDA runtime/launch plumbing replaced with HIP compatibility calls; new tests, synthetic/model parity checks and logit gate added |
| Packed-INT4 loading, verification pins, tensor layout and packing (`glimmer/weights/`, `glimmer/weights/pins.inc`, `runner/glimmer_runner.cu` weight setup) | Alesha's packed-INT4 sm86 reference; model files pinned from `meta-models/Muse-Glimmer-1.5-30B-INT4` and `…-assistant` | Retained the official packed-INT4 contract and pin verification; added/adjusted the gfx1100 host path; model weights are not distributed |
| Linear / quantization kernels and prefill adapter (`glimmer/kernels/linear.cu`, `linear.cuh`, `linear_*.cuh`, `glimmer/prefill/linear.cu`, `norm_quant_sm86.cu`) | Contract and reference behavior from Alesha's sm86 implementation; CUDA `mma.sync`/WMMA-oriented code was not HIP-buildable | Reimplemented for gfx1100 with HIP/WMMA i8/BF16 kernels, native nibble expansion and ordered reductions; performance-only changes preserve the reference arithmetic contract |
| Attention / norm kernels (`glimmer/kernels/attn_*.cu/.cuh`, `attn_tile.cuh`, `attn_wmma.cuh`, `glimmer/prefill/attention.cu`, `glimmer/draft/joint_kv.hpp`, `conv.cuh`) | Alesha's sm86 reference interfaces and numeric contract | HIP scalar fallbacks and WMMA attention implementations added; QKᵀ uses gfx11 WMMA, P·V stays scalar FP32 where required for parity |
| Python chat/HTTP frontend and protocol (`glimmer_serve.py`, `glimmer_protocol.py`) | Alesha's `engine/src/glimmer15/glimmer_serve.py` and `glimmer_protocol.py` | Carried over/adapted; paths, defaults and repository-specific documentation updated here |
| Compatibility layer (`compat/`) | New in this HIP/gfx1100 port | CUDA-to-HIP shims (`cuda_*`/cooperative groups/math constants) needed to compile the inherited host and kernel sources with `hipcc`; no upstream CUDA SDK code |
| Parity tests, CPU references, logit gate and baselines (`tests/parity/*`, `tests/test_block_*`, `tests/test_requests.cpp`, `tests/logit_gate.py`, `tests/baselines/logit_gate_v2.npz`) | Test concepts and part of the sm86 test suites from Alesha's reference; private sm86 reference tensors were not available | Ported to HIP/CPU; added synthetic tests, packed-INT4 model-weight CPU checks, logit gate and `logit_gate_v2` baseline. Fixture-backed modes requiring private tensors are omitted or use synthetic/model checks |
| Greedy multi-block head argmax epilogue (`argmax_rows_kernel` pattern in `glimmer/kernels/linear.cu`) | Pattern adapted from Strata/NemoChonk `engine/src/kernels/cuda/verify_kernels.cu` (`argmax_rows_kernel` / `ArgRow`), by the Strata/NemoChonk contributors | Reimplemented for gfx1100 inside the linear epilogue; bitwise tie rule preserved |
| Research references for performance work (not code origins) | llama.cpp `ggml/src/ggml-cuda/mmq-few.cu` and related notes were consulted for ideas such as few-row WMMA structure, activation/scale factoring and in-register nibble decode; no llama.cpp source files are included | Used as design guidance only; gfx1100 kernels were written and benchmarked locally |
| Regression-test baseline `tests/baselines/logit_gate_v2.npz` | Generated locally on 2026-12-20 with the pinned packed-INT4 target + DFlash-2 assistant using `tests/logit_gate.py record` | Stores logits and greedy token IDs for three fixed prompts; see `tests/logit_gate.py` for checks |
| `third_party/nlohmann/json.hpp` | nlohmann/json, Copyright (c) 2013–2025 Niels Lohmann | Carried as a vendored MIT dependency with its license in `third_party/nlohmann/LICENSE.MIT` |
| Repository documentation, HIP/gfx1100 optimization work and compatibility changes | Eduard-Lukas, with substantial AI assistance documented in `README.md` (ds41 1214 via Hermes Agent v0.21.1) | New or adapted for this port; MIT license retained |

## Model weights

The target and assistant weights themselves are not in this repository. The
host pins the expected file sizes and SHA-256 prefixes in
`glimmer/weights/pins.inc` (`meta-models/Muse-Glimmer-1.5-30B-INT4` revision
`a40eef960bfbb0afd41ced4ba1fc168f46d968bf` and assistant revision
`1966a87abdb368b106ae19d1382667ecf6d0b928`). Model licensing and usage terms
remain with the model publisher.

## License

MIT; see [`LICENSE`](LICENSE). The original Strata copyright and license
notice is retained. Third-party components retain their own licenses; see
`third_party/nlohmann/LICENSE.MIT`.
