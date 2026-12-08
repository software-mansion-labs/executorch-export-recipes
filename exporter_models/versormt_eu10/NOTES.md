# versormt_eu10

versorMT-EU10: one 45M-parameter encoder-decoder that translates between any two of
de, el, en, es, fr, it, nl, pl, pt, ro (90 directions). Source weights: HF
`software-mansion/versorMT-EU10`; reference inference code: GitHub
`software-mansion-labs/versorMT-EU10` (`versormt` on PyPI). All exports target ExecuTorch 1.6
(react-native-executorch native libs v0.11.5).

## Contract

```
encode(input_ids i64[1,S], attention_mask i64[1,S], languages i64[2]) -> 6 x f32[8,S,64]   (k_0, v_0, ..., k_2, v_2)
decode(input_ids i64[1,1], cache_position i64[1], attention_mask i64[1,S], 6 x f32[8,S,64]) -> f32[1,1,100000]
```

`languages` = `[source, target]` as indices into the config's language order. The
languages are not tokens: they select per-language matrices (`maps` before the encoder,
`hidden_rotations` after it). The reference folds `R_y` into every decoder layer's
cross-attention K/V weight; here the encoder output is rotated once (`(h R_y) W^T`), the
same product with one weight per layer. `decode` does not depend on the languages.

The source is the SentencePiece ids alone (no `<s>`/`</s>`). Decoding starts from `<s>`
(id 1) and stops on `</s>` (id 2). The self-attention KV cache lives in the program (512
target positions). `S` is dynamic 1..512, except QNN (static 128, pad + mask).
`<unk>` is pinned to -1e4 in the output bias (the reference bans it every step).

`_versor.py` is the port. Eager parity with the reference: max |diff| 4e-4 on cross K/V
and logits, greedy output identical on 30/30 sentences.

## Tokenizer

`_tokenizer.py` turns `model/tokenizer.model` (Unigram, nmt_nfkc) into a `tokenizer.json`
(Precompiled + WhitespaceSplit/Metaspace + Unigram, no post-processor). Ids match
SentencePiece on all 20,103 FLORES-200 dev+devtest lines of the 10 languages plus edge
cases. Decoded text differs only in how `<unk>` renders.

## Decoding: greedy

FLORES-200 devtest, first 200 sentences, PyTorch reference, chrF:

| direction | beam 4 (model default) | greedy, no repeated 3-gram |
|---|---|---|
| en->de | 61.19 | 60.31 |
| en->pl | 49.48 | 49.27 |
| de->en | 62.92 | 62.73 |
| pl->en | 53.95 | 53.96 |
| fr->es | 51.93 | 52.00 |
| el->ro | 52.38 | 52.29 |

Greedy costs 0-0.9 chrF and needs no batched cache reorder, so the exports and RNE
decode greedily. The 3-gram ban is applied by the caller.

## Precision

The logits are large: the head projection's output has norm ~390 against embeddings of
norm ~5, so a small relative error in the output table moves logits by several units
(median top-1/top-2 margin 3.5). Measured on 371 real decode steps, top-1 agreement with
fp32: output table int8 per-row 0.64, int8 g32 0.74, bf16 0.978, fp16 0.995. The
embedding -> `src_proj` path is as sensitive. Eager, 40 sentences each, chrF en->de / pl->en
(fp32 58.48 / 56.01):

| quantized part | chrF |
|---|---|
| embedding table int8 (per-row; g32 50.4 / 46.5) | 43.50 / 38.06 |
| `lm_head` 8da8w or int8 weight-only | 41.45 / 42.32 |
| `src_proj` 8da8w | 46.24 / 41.82 |
| encoder, decoder, `head_proj`, cross K/V 8da8w (each alone) | within ±0.4 |
| embedding fp16 | 58.44 / 56.05 |

So `embed`, `src_proj`, `head_proj` and `lm_head` (`_versor.PRECISE`) compute in fp32 in
every variant; the quantized variants quantize everything else except the expert routers.
The first int8 exports, which quantized everything, scored mean chrF 25 (XNNPACK) and 38
(MLX).

## Delegation

XNNPACK: encode 2 delegate calls, decode 4 (split only by the six in-place `index_put_`
cache writes). Getting there from 34 / 16 needed: q/k/v, RoPE halves, `w13` and the
router as separate Linears (no chunk/slice of dynamic-shaped tensors), the MoE one-hot
as `1 - clamp((max - r_e) * 1e4, 0, 1)` (XNNPACK has no argmax, amax or comparisons), the
query-cap norm as a 4D mean + rsqrt, and `bmm` for the language matrices (a portable `mm`
there costs milliseconds). MLX: one delegate per method. Vulkan: encode one Vulkan
delegate (+ the fp16 embedding lookup on CPU), decode the XNNPACK int8 graph.

## Host results (FLORES-200 devtest, 200 sentences x 8 directions, greedy)

Directions en-de, en-pl, de-en, pl-en, fr-es, el-ro, it-nl, pt-en. "identical" = same text
as the PyTorch reference greedy. Runtime: fork 1.6 pybindings (2f13334f8, the v0.11.5-libs
source). Host timings were taken under load and are left out; speed is a device question.
Vulkan cannot run on the host.

| variant | size | mean chrF | identical | encode | decode/step |
|---|---|---|---|---|---|
| reference greedy (PyTorch) | - | 56.02 | - | - | - |
| xnnpack fp32 | 232 MB | 56.02 | 1600/1600 | | |
| xnnpack int8 | 121 MB | 55.94 | 934/1600 | | |
| mlx bf16 | 185 MB | 55.85 | 630/1600 | | |
| mlx int8 | 156 MB | 55.80 | 605/1600 | | |

Per direction (chrF), xnnpack fp32 / xnnpack int8 / mlx bf16 / mlx int8: en-de 60.31 / 60.37 /
59.84 / 59.79, en-pl 49.27 / 48.95 / 49.20 / 49.03, de-en 62.73 / 62.65 / 62.58 / 62.65, pl-en
53.96 / 53.75 / 53.71 / 53.59, fr-es 52.00 / 51.98 / 51.95 / 51.74, el-ro 52.29 / 52.28 / 52.08 /
52.09, it-nl 51.58 / 51.58 / 51.68 / 51.79, pt-en 66.02 / 65.92 / 65.78 / 65.69.

The XNNPACK files exported through the harness with stock `executorch==1.6.0` (this uv
project) differ in bytes from the fork-env exports but translate identically (100/100).

## Device results (Galaxy S26 Ultra, Snapdragon, libs v0.11.5)

Standalone runner, `nice -n 19`, 2 warm-up runs, the same 8 directions x first 50 sentences
(400 cases, ~36 tokens each). "identical" = same text as the host run of xnnpack fp32 (for
vulkan) or of the same file.

| variant | load | encode median | decode median / token | sentence mean | mean chrF | identical |
|---|---|---|---|---|---|---|
| xnnpack int8 | 151 ms | 3.54 ms | 1.90 ms | 71 ms | 57.50 | 362/400 |
| xnnpack fp32 | 235 ms | 8.04 ms | 2.33 ms | 93 ms | 57.57 | 400/400 |
| vulkan fp16 | 715 ms | 11.60 ms | 2.04 ms | 84 ms | 57.49 | 286/400 |

Vulkan's decode is the XNNPACK int8 graph, so only encode runs on the GPU, and it is 3.3x
slower than XNNPACK int8 encode. XNNPACK int8 stays the Android default; Vulkan is not
published.

## Decode speed: the factored output table (2026-12-04)

S26 Ultra profile of one int8 decode step (40 forced steps x 40 sentences, same thermal round):
shipped 1.45 ms; without the 100k output table 0.70 ms; also without the routed experts 0.42 ms.
The fp32 output table (51 MB read per token) was ~0.8 ms of the step.

Its rows are a shared mean (norm 5.2) plus a small per-token part (norm 0.35), and that part
still has a few dominant directions. Top-1 agreement with fp32 over 3431 decode steps:

| output table | agreement |
|---|---|
| int8 per-row (raw) | 64-70% |
| mean fp32 + int8 rest | 97.6% |
| mean + top 8 directions fp32 + int8 rest (`FactoredHead`) | 99.83% |
| fp16 | 99.95% |

`FactoredHead` is used by the XNNPACK and MLX int8 variants (same contract, same logits):

| variant | size | host chrF (1600) | S26 decode / token (A/B, 3 rounds) |
|---|---|---|---|
| xnnpack int8, fp32 table | 121 MB | 55.94 | 1.48 / 1.79 / 1.53 ms |
| xnnpack int8, factored | 86 MB | 55.95 | 1.00 / 1.01 / 1.07 ms |
| mlx int8, fp32 table | 156 MB | 55.80 | - |
| mlx int8, factored | 122 MB | 55.97 | - |

S26 full run of the factored int8 (400 sentences): chrF 57.51 (fp32-table int8 57.50).

Tried and dropped: in-graph `topk` over 100k with an exact rescore (portable `topk` costs more
than the table it saves); block-max two-stage (3.2 ms, portable gather/bmm); fp16 table on
XNNPACK (~10% faster); a 128-position cache (no gain); int4 residual (< 97% agreement).

QNN (QAIRT 2.51, v0.11.5 libs, SM8850, static source 128, both methods fp16): the cache write
`k_cache[:, pos] = k` fails HTP graph prepare; a positions-first cache `[T, H, Dh]` compiles to one
delegate per method. Decode 2.64 ms/token (decoder layers alone 1.55 ms vs 0.70 on XNNPACK),
encode 1.95 ms (XNNPACK 3.3), chrF 57.41. Not shipped: decode is slower than the CPU.

## iPhone 16 (2026-12-07)

apps/benchmarks Release, en→de passage end to end (120 units), 3 runs each,
run `versormt-v2b` (`apps/benchmarks/results/versormt-v2b-ios-iPhone17-3.jsonl`
in react-native-executorch). Files served from the Mac over the LAN.

| variant | runs (ms) | mean | peak MB | load ms |
|---|---|---|---|---|
| XNNPACK int8 v2 (factored head) | 47.5 / 47.3 / 47.3 | 47.4 | ~166 | 92 |
| XNNPACK int8 v1 | 70.1 / 76.7 / 77.3 | 74.7 | 174-184 | 90 |
| MLX int8 v2 | 64.1 / 65.3 / 65.1 | 64.8 | 124-137 | 70-75 |
| MLX bf16 v2 | 67.4 / 67.3 / 65.9 | 66.8 | 138-149 | 69-72 |

v2 is 1.58x v1 on XNNPACK. XNNPACK int8 is 1.37x faster than MLX int8, so the
RNE registry pins `{ ios: 'XNNPACK_INT8' }`; MLX uses ~30-40 MB less memory.

## MLX fused decoder probe (2026-12-07, run `versormt-v3`)

Probe (now `mlx/_fast.py`): fused qkv + mlx::rope +
custom_sdpa, aten sdpa for cross-attention, MoE as router + argmax + gate lookup + one w13 + one w2.
Decode 454 -> 213 MLX instructions. Host chrF 55.99 (int8), 56.01 (bf16). Host decode/step:
old MLX int8 1.59, fused 1.02, XNNPACK 1.20 ms.

iPhone 16, en->de passage, 28 decode steps (bench `execution.perIteration`):

| variant | pipeline median (ms) | min | encode | decode/step |
|---|---|---|---|---|
| XNNPACK int8 v2 | 47.2-47.6 | 42.9 | 3.3 | 1.47 |
| MLX int8 v2 (shipped) | 64.9-65.5 | 55.8 | 6.7-8.5 | 1.91-2.00 |
| MLX int8 fused | 55.8 / 74.2 / 75.3 | 43.3 | 7.6-9.4 | 1.74-2.10 |
| MLX bf16 fused | 76.0-81.0 | 58.4 | 5.5-6.9 | 2.42-2.68 |

Fused int8 best case ties XNNPACK but is bimodal (max 113-124 ms) and non-graph time doubles
(3.5 -> 8 ms): consistent with CPU/GPU ping-pong at one sync per token keeping both at low clocks.
int8 encode is ~2x slower than bf16 encode on the iPhone GPU (qmm at T=S).

## MLX decode_k: K greedy steps per call (2026-12-07, run `versormt-k`)

`decode_k(token, position, mask, history[1,512], *cross_kv) -> tokens[1,K]`: in-graph argmax, the
3-gram ban as scatter_add over the history, steps after `</s>` dropped by the caller. Host output is
bit-identical to single-step decoding (1600/1600, chrF 55.99; bf16 encoder 55.94). RNE runner uses
it when the schema has `decode_k` (`versorTranslation.ts`, variant `steps`).

iPhone 16, same en->de passage (28 tokens), 3 runs each:

| variant | pipeline median (ms) | encode | decode total | non-model |
|---|---|---|---|---|
| XNNPACK int8 v2 | 48.6 / 48.9 / 49.1 | 3.3 | 42.5 (28 calls) | 2.8 |
| MLX int8 K=4 | 53.5 / 36.2 / 42.9 | 6.5-12.7 | 29-42 (7 calls) | 0.5 |
| MLX int8 K=8 | 41.4 / 41.6 / 41.7 | 7.3-7.5 | 34.2 (4 calls) | 0.4 |
| MLX int8 K=8, bf16 encoder (135 MB) | 44.4 / 38.2 / 37.1 | 3.7-5.5 | 33-39 (4 calls) | 0.4 |

K=8 is 1.17x XNNPACK and stable; with a bf16 encoder 1.28x (median of the last two runs).

## MLX shipped graph (2026-12-07)

`mlx/export.py` now builds the fused graph + `decode_k` (K=8) from `mlx/_fast.py`; int8 keeps the encoder bf16.
Host FLORES (8 dirs x 200, greedy): int8 55.94 (hyps byte-identical to the iPhone-measured k8e probe), bf16 56.01.
Uploaded to HF `software-mansion/versorMT-EU10` @ 8dc47456 (int8 134881156 B, bf16 162744578 B); previous MLX files stay at df913671.
Gotcha: passing one tensor object as both `input_ids` and `attention_mask` to torch.export aliases them; the encoder then
masks with the token ids (chrF ~1). Use distinct example tensors.

iPhone 16 (2026-12-08, battery 1% and charging), shipped files @ 8dc47456, 5 runs each, en->de passage, median ms:
XNNPACK int8 48.0 / 47.5 / 47.8 / 47.6 / 47.8 (enc 3.3, 28 calls 41.5, other 2.8).
MLX int8 (bf16 encoder, decode_k) 43.2 / 38.5 / 47.2 / 37.3 / 46.1: two modes, fast ~37.5 (enc 3.7-4.0, decode 33-34) and
slow ~46.5 (enc 5.8-6.0, decode 41-42), other 0.4-0.5. With the 3 earlier k8e runs (44.4/38.2/37.1): mean 41.5, the same as
the int8-encoder k8 (41.4/41.6/41.7, 3 runs). Run `versormt-ship`.

MLX bf16 dropped (2026-12-08), as XNNPACK fp32 was: 56.01 vs 55.94 chrF for int8, 163 vs 135 MB, slower decode.
The last bf16 file stays at HF 8dc47456.

RNE end to end after the #1673 empty-output fix (2026-12-08, models from HF tag v1.0.0, run `versormt-fix`, 3 runs each,
en->de passage, output 120 chars in every run): iPhone 16 XNNPACK int8 47.4 / 47.0 / 47.0 ms, MLX int8 42.7 / 43.9 / 43.3 ms;
Galaxy S26 Ultra XNNPACK int8 35.0 / 36.9 / 37.6 ms. Runs `versormt-k` and `versormt-ship` returned empty text (units 0)
from that bug; their timings stand (decode call counts unchanged).

RNE #1673 (merged 2026-12-08) has no platform pin: MLX int8 is the iOS default, XNNPACK int8 the Android one.
