# gemma4 notes

Gemma 4 E2B text decoder, MLX backend, int4. Model code vendored under
`_text_decoder/` (bit-for-bit copy of the executorch
`examples/models/gemma4/text_decoder/` package); `export.py` transcribes the body
of `export_gemma4_e2b_mlx`.

## Export settings are the on-device-tested invocation (not function defaults)

The recipe is the executorch `export_mlx_standalone.py`, whose `export()` calls
`export_gemma4_e2b_mlx` with the BAKED-IN, on-device-tested settings (its docstring:
"int4 / group_size 64, bf16, compile-friendly"):

- `dtype="bf16"`, `qlinear="4w"`, `qembedding="4w"`, `group_size=64`,
  `compile_friendly=True`, `max_seq_len=2048`.

These are NOT the `export_gemma4_e2b_mlx` function-signature defaults (fp32 / gs32 /
compile_friendly=False) — they are the values the standalone passes, which produced
the published `gemma4_e2b_mlx_int4.pte`. `export.py` bakes these same values, so it is
faithful to the recipe's actual invocation.

Structural-only: the MLX backend needs an executorch source build, so the real export
runs there (the published .pte already exists on HF).

## Core ML: not supported, and not attempted

This model has **no Core ML export and is not expected to get one.** Apple-silicon
acceleration here is MLX only (see `mlx/export.py`), which additionally requires the
software-mansion-labs ExecuTorch fork -- the PyPI wheel produces an MLX payload the
RNE runtime cannot load.

**Why Core ML is not on the table.** This is an autoregressive decoder driven by a
mutable KV cache. ExecuTorch's Core ML backend has no practical path for that: the
cache is a mutable buffer carried across calls, and the decode step needs a growing
sequence dim. Core ML's dynamic-shape support is the exact area where we already
have a confirmed, filed defect -- non-CPU compute paths reject shapes Core ML infers
as data-dependent (apple/coremltools#2825, see `docs/coremltools-2825-repro.md`).

**Status: a judgment call, not a measured result.** Nobody has run this model through
the Core ML backend and collected a failure. It is not attempted because the cost is
high and the prior is bad, not because it was tried and rejected. If Core ML gains
usable stateful-KV-cache support, this is worth revisiting.

## Text runner contract (react-native-executorch TypeScript runner)

All three backends export `forward(tokens[1, S], input_pos[1]) -> float32
[1, vocab]` with an embedded `get_model_schema`, at the context length in the
vendored `<backend>/e2b/config.json` (the single source of truth for the runner
constants and the I/O contract). The configs describe what we export, not the
older published `.pte`s (vector `input_pos`, `[1, S, vocab]` logits).

| backend | port | prefill bound (`get_max_seq_len`) | notes |
|---|---|---|---|
| xnnpack | `_gemma4_edge/` | 512 | quantized from the bf16 checkpoint, then retargeted to fp16 |
| vulkan | `_gemma4_edge/` | 128 | per-layer embeddings int4 (the 1.4.1 fork's Vulkan partitioner does not claim int2) |
| mlx | `_text_decoder/` | 512 (graph bound 511, the sliding window) | `compile_friendly=False`, non-strict trace |

- `_edge_adapters.py` fits the edge recipes to the contract by swapping names
  inside `_gemma4_edge.export.pipeline` (start position expanded in-graph via a
  cumsum, last-position fp32 logits); `_gemma4_edge/` itself is unmodified.
- `_lean_load.py` builds the model without initializing weights and assigns the
  memory-mapped checkpoint. Without it E2B (~5B params) materializes in fp32
  first and no 16 GB machine survives the load. The MLX exporter likewise
  quantizes the 2.35B-param per-layer embedding table in row chunks.
- Export with the software-mansion-labs ExecuTorch fork (`@ms/separate-backends-1.4.1`):
  the PyPI wheel serializes MLX graphs with a different op numbering, which the
  RNE runtime rejects with `InvalidProgram`.

## MLX rewind safety

Sliding attention uses a context-sized absolute-position KV cache with a
window mask. Retaining past entries allows `reset(targetPos)` to rewind across
multiple windows; future cache slots remain masked until overwritten. This
uses more memory than a ring buffer. The same change is carried in the omni
model's owned copy. Device memory and latency need remeasurement.

## PR #3 review validation

Review fixes were checked with 17 local regression cases covering config loading,
context/dtype declarations, schema validation, output casts and restoration after
export failure, and sliding masks before/after long rewinds in both model copies.
All passed with torch 2.14.0. The exporter was mocked for the cast/cleanup tests;
these checks do not establish full-model parity or delegate execution. All changed
configs loaded through the registry (51 variants), and Bielik's two variants
passed CLI dry-run. Python parsing and `git diff --check` passed.

No revised `.pte` was produced. Full eager/artifact parity, task quality,
delegation, device memory, and latency remain unverified. In particular, measure
the memory increase from the absolute-position MLX sliding caches before shipping.

## XNNPACK sliding attention rewinds

The XNNPACK text recipe retains int8 K/V at absolute positions for the
configured 4,096-token context. Its sliding attention mask still applies the
512-token receptive field. A runner can rewind to any position in a valid
cached prefix, including after advancing past the former 1,024-token ring.
Retaining the full prefix adds about 18 MiB of int8 K/V storage across the
12 sliding donors, plus their quantization parameters. The XNNPACK decoder
only dequantizes the span around the current chunk, at most 1,024 positions
for the configured 512-token prefill. It presents those positions in the
original ring's slot order to preserve the attention reduction order. MLX and Vulkan text recipes already
address their cache by absolute position.

`tools/verify_gemma_cache_rewind.py --export` covers long rewinds, position-zero
restarts and subsequent appends on small eager and XNNPACK programs.
