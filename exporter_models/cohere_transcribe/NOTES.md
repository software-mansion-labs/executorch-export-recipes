# cohere_transcribe notes

[Cohere Transcribe 2.0 nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (Apache-2.0, 14
languages): a FastConformer encoder and a 4-layer text decoder, for react-native-executorch's Cohere Transcribe task
([react-native-executorch#1691](https://github.com/software-mansion/react-native-executorch/pull/1691)). The modules
in `_cohere_transcribe.py` wrap transformers' `cohere_asr_v2` weights (5.27.0); upstream ships no `.pte`, so
`xnnpack/config.json` is local.

## The .pte contract

Three methods, constants from the config, and a baked `get_model_schema`:

| method | in | out |
|---|---|---|
| `encode` | `f32[T]` 16 kHz, T = 1280·b, b 2..437 (0.16..34.96 s) | `f32[8,8,S,128]` cross-attention K/V of the 4 decoder layers, S = b |
| `decode` | `i64[1,1]` token, `i64[1]` position, the `encode` output | `f32[1,16384]` logits |
| `align` | `f32[T]`, as `encode` | `f32[S,14965]` CTC log-probs (80 ms), `f32[8S,2]` word start/end log-sigmoid (10 ms) |

The task feeds the prompt `▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|clean||verbatim|> <|lang|>` one
token per `decode` call (`<|unklang|>` detects the language), then decodes greedily until `<|endoftext|>`
(`get_eos_id`). The self-attention cache (256 slots, `get_max_tokens`) lives in the program and is masked by
position, so a new clip starts again at position 0. `align` is only run for word timestamps: it recomputes the
encoder up to block 18 (ExecuTorch stores the weights `encode` and `align` share once) and returns what
transformers' `align_word_timestamps` reads.

## Port decisions

- **Mel front end in the graph**: pre-emphasis, centred STFT as a conv1d with a DFT kernel (ExecuTorch has no
  `stft`), Slaney mel, log, per-feature normalisation. The extractor's frame past `T // 160` is dropped instead of
  masked.
- **Whole 80 ms blocks**: the encoder's three stride-2 convolutions then divide exactly (S = blocks), which
  `torch.export` needs. The task trims the last < 80 ms.
- **No dither**: the processor adds seeded 1e-5 noise; skipping it keeps the output deterministic (27 of 28 test
  clips identical to transformers' output, the other differs by one comma).
- **Cross-attention K/V once per clip** in `encode` (k_norm applied): recomputing them per token would cost about
  3.7 GFLOP a step at 35 s. `alloc_graph_input=False` lets `decode` read them where the caller holds them.

## Quantization (`quantize: mixa`)

8da8w per-channel for the output head, the projector and the decoder layers; 8da4w group 32 for every other linear,
including the encoder's pointwise convolutions (rewritten as linears, exact) and a 4-bit group-32 embedding (the
`export_llm` "4,32" format, which react-native-executorch's runtime has a kernel for). The word timestamp (CTC) head
is 8-bit per-channel, the word boundary head fp32. The 8-bit groups come from a per-module sensitivity scan
(teacher-forced KL against fp32, each group quantized alone, on FLEURS and Common Voice calibration clips): the head,
projector and decoder carry most of 4-bit's damage, the encoder's is spread thin. All-4-bit (`8da4w-all`, 264 MB)
loses 0.7 CER points in Korean with the task's retry; `mixa` loses 0.5.

Accuracy (greedy, clean mode, language given; WER en/fr/de, CER ko/ja; SLURP en, Speech-MASSIVE validation fr/de/ko,
FLEURS test ja; 2,321 clips) with the task's "no speech" retry:

| | en | fr | de | ko | ja |
|---|---:|---:|---:|---:|---:|
| this file | 11.1 | 6.3 | 8.4 | 5.6 | 4.2 |
| fp32 export | 11.3 | 6.6 | 8.4 | 5.1 | 4.2 |

## Artifact

`cohere_transcribe_2_0_nano_xnnpack_8da4w_mixed.pte`, 321,779,924 bytes, sha256
`228816424a01ff63b898fee178d41c75b265c68a6ce745ab3ac52dbbc6906062`, from

```bash
uv run --locked --project exporter_models/cohere_transcribe exporter export cohere_transcribe --backend xnnpack --output-dir <dir>
```

This recipe rebuilds it byte for byte (macOS arm64, the locked stack). The tokenizer is the base model's
`tokenizer.json`, unchanged; word timestamps also need its `alignment_tokenizer/tokenizer.json`.

## Validation

```bash
uv run --project exporter_models/cohere_transcribe python exporter_models/cohere_transcribe/tools/check.py parity
uv run --project exporter_models/cohere_transcribe python exporter_models/cohere_transcribe/tools/check.py check <dir>/cohere_transcribe_2_0_nano_xnnpack_8da4w_mixed.pte
```

Host results (macOS arm64, ExecuTorch Python runtime), on the base model's 28 test clips:

- `parity`: 27/28 token-identical to transformers' `generate`; the other differs by one comma in Chinese, from the
  dither transformers adds.
- `check`: 16/28 token-identical to the eager fp32 modules; the rest differ by quantization drift (punctuation,
  hyphenation, case, a few words), 0.4 % CER against transformers' transcripts overall.
- The program's method shapes and constants match `xnnpack/config.json`.

On the iOS simulator through react-native-executorch's task, word timestamps match the full-precision model's to
20 ms for 94 % of 825 words (98 % within 80 ms). Not yet measured on a physical device.
