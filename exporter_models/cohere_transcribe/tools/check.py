"""Validation for the cohere_transcribe export, on the 28 clips (2 per language) the model repo ships in tests/.

    uv run --project exporter_models/cohere_transcribe python exporter_models/cohere_transcribe/tools/check.py parity
        the eager export modules vs transformers' generate, token for token
    uv run --project exporter_models/cohere_transcribe python exporter_models/cohere_transcribe/tools/check.py check PTE
        the .pte's encode/decode vs the eager fp32 modules, token for token (a quantized program shows its drift),
        and encode's word timing outputs: the CTC head's best class per frame and the boundary scores
"""
import importlib.util
import json
import sys
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location("cohere_transcribe_tools_model", Path(__file__).resolve().parent.parent / "_cohere_transcribe.py")
ct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ct)


def prompt_ids(proc, lang, mode="clean"):
    """The processor's decoder_input_ids for one clip (▁ + the chat template's tokens)."""
    import numpy as np
    inp = proc.apply_transcription_request(np.zeros(ct.SR, dtype=np.float32), language=lang, transcript_mode=mode)
    return inp["decoder_input_ids"][0].tolist()


def greedy(encode, decode, audio, prompt, eos, trim=True):
    """Greedy decoding as react-native-executorch's task runs it, audio trimmed to whole 80 ms blocks."""
    kv = encode(audio[: audio.shape[0] // ct.BLOCK * ct.BLOCK] if trim else audio)
    out, logits = [], None
    for p, t in enumerate(prompt):
        logits = decode(torch.tensor([[t]]), torch.tensor([p]), kv)
    pos = len(prompt)
    while pos < ct.MAX_TOKENS:
        t = int(logits.argmax(-1))
        if t == eos:
            break
        out.append(t)
        logits = decode(torch.tensor([[t]]), torch.tensor([pos]), kv)
        pos += 1
    return out


def clips():
    """The model repo's own test clips: {id, lang, path}."""
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download(ct.MODEL, allow_patterns=["tests/*"])) / "tests"
    rows = json.loads((root / "samples.json").read_text())["samples"]
    return [{"id": r["sample_id"], "lang": r["language"], "path": str(root / r["audio"])} for r in rows]


def wav(path):
    import soundfile as sf
    a, sr = sf.read(path, dtype="float32")
    assert sr == ct.SR and a.ndim == 1, (path, sr, a.shape)
    return torch.from_numpy(a)


def parity():
    proc, model = ct.load()
    enc, dec = ct.Encode(model, proc).eval(), ct.Decode(model).eval()
    eos, same, rows = model.config.eos_token_id, 0, clips()
    for c in rows:
        audio = wav(c["path"])
        inp = proc.apply_transcription_request(audio.numpy(), language=c["lang"], transcript_mode="clean")
        with torch.inference_mode():
            ref = model.generate(**inp, max_new_tokens=ct.MAX_TOKENS)[0, inp["decoder_input_ids"].shape[1]:].tolist()
            ref = [t for t in ref if t not in (eos, model.config.pad_token_id)]
            got = greedy(enc, dec, audio, inp["decoder_input_ids"][0].tolist(), eos, trim=False)
        same += got == ref
        if got != ref:
            print(f"DIFF {c['id']}\n  hf : {proc.decode([ref], skip_special_tokens=True)[0]}\n  us : {proc.decode([got], skip_special_tokens=True)[0]}")
    print(f"parity: {same}/{len(rows)} clips token-identical (eager modules vs HF generate, dither on in HF)")


def check(pte):
    from executorch.kernels import quantized  # noqa: F401  (embedding_4bit, as the app's runtime has)
    from executorch.runtime import Runtime
    program = Runtime.get().load_program(str(pte))
    e, d = program.load_method("encode"), program.load_method("decode")
    proc, model = ct.load()
    enc, dec = ct.Encode(model, proc).eval(), ct.Decode(model).eval()
    timed = ct.TimedEncode(model, enc).eval()
    eos, same, rows = model.config.eos_token_id, 0, clips()
    ctc_agree, ctc_frames, boundary_err = 0, 0, 0.0
    for c in rows:
        audio = wav(c["path"])
        audio = audio[: audio.shape[0] // ct.BLOCK * ct.BLOCK].contiguous()
        with torch.inference_mode():
            _, ctc, boundary = timed(audio)
        _, got_ctc, got_boundary = e.execute([audio])
        ctc_agree += int((got_ctc.argmax(-1) == ctc.argmax(-1)).sum())
        ctc_frames += ctc.shape[0]
        boundary_err = max(boundary_err, float((got_boundary.exp() - boundary.exp()).abs().max()))
        prompt = prompt_ids(proc, c["lang"])
        with torch.inference_mode():
            want = greedy(enc, dec, wav(c["path"]), prompt, eos)
        got = greedy(lambda a: e.execute([a.contiguous()])[0], lambda t, p, kv: d.execute([t, p, kv])[0],
                     wav(c["path"]), prompt, eos)
        same += got == want
        if got != want:
            print(f"DIFF {c['id']}\n  eager: {proc.decode([want], skip_special_tokens=True)[0]}\n  pte  : {proc.decode([got], skip_special_tokens=True)[0]}")
    print(f"check: {same}/{len(rows)} clips token-identical (.pte vs eager fp32)")
    print(f"timing: CTC best class agrees on {ctc_agree}/{ctc_frames} frames, boundary probability off by "
          f"{boundary_err:.3f} at most")


if __name__ == "__main__":
    if sys.argv[1:2] == ["parity"]:
        parity()
    elif sys.argv[1:2] == ["check"] and len(sys.argv) == 3:
        check(Path(sys.argv[2]))
    else:
        sys.exit(__doc__)
