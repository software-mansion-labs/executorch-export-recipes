import importlib.util
import json
import sys
from pathlib import Path

import torch

_MODEL_DIR = Path(__file__).resolve().parent.parent


def _load_model_code():
    name = "cohere_transcribe_xnnpack_model"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _MODEL_DIR / "_cohere_transcribe.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def constants(ct, model, variant, kv, ctc_vocab):
    """get_model_schema plus the config's constants, checked against the model and the programs just exported."""
    block, s_max = ct.BLOCK, ct.SR * ct.MAX_SECONDS // ct.BLOCK
    t_min, t_max = block * 2, block * s_max
    l2, heads, _, dim = kv.shape
    const = lambda v: {"kind": "constant", "value": v}
    rng = lambda lo, hi: {"kind": "range", "range": {"min": lo, "max": hi, "step": 1}}
    f32 = lambda *s: {"kind": "Tensor", "dtype": "float32", "shape": list(s)}
    i64 = lambda *s: {"kind": "Tensor", "dtype": "int64", "shape": list(s)}
    vocab = model.config.decoder_config.vocab_size
    samples = {"kind": "range", "range": {"min": t_min, "max": t_max, "step": block}}
    cross_kv = f32(const(l2), const(heads), rng(2, s_max), const(dim))
    schema = {  # react-native-executorch reads a dynamic dim as its upper bound unless the program says otherwise
        # cross-attention K/V, then word timing: CTC log-probs per encoder frame (80 ms), start/end log-sigmoid per
        # spectrogram frame (10 ms)
        "encode": {"inputs": [f32(samples)],
                   "outputs": [cross_kv, f32(rng(2, s_max), const(ctc_vocab)),
                               f32({"kind": "range", "range": {"min": 16, "max": 8 * s_max, "step": 8}}, const(2))]},
        "decode": {"inputs": [i64(const(1), const(1)), i64(const(1)), cross_kv], "outputs": [f32(const(1), const(vocab))]},
    }
    for spec in schema.values():
        spec["runtimeConstraints"] = []  # RNE's parser requires inputs, outputs and this

    # The constants come from the config; they must agree with the model and the program built above.
    consts = {"get_model_schema": json.dumps(schema), **variant["constants"]}
    derived = {"get_max_tokens": ct.MAX_TOKENS, "get_sample_rate": ct.SR, "get_max_samples": t_max,
               "get_min_samples": t_min, "get_block_samples": block, "get_eos_id": model.config.eos_token_id,
               "get_decoder_start_id": model.config.decoder_start_token_id}
    assert variant["constants"] == derived, (variant["constants"], derived)
    return consts


def export(config: dict, out_dir: str) -> str:
    """encode / decode in one program, plus the constants react-native-executorch's task reads."""
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
        XnnpackPartitioner,
    )
    from executorch.exir import ExecutorchBackendConfig, to_edge_transform_and_lower
    from executorch.exir.passes import MemoryPlanningPass
    from torch.export import Dim
    from torch.export import export as texport

    ct = _load_model_code()
    variant = config["variant"]
    proc, model = ct.load()
    ct.quantize(model, variant["quantize"])
    enc, dec = ct.Encode(model, proc).eval(), ct.Decode(model).eval()
    timed = ct.TimedEncode(model, enc).eval()
    block, s_max = ct.BLOCK, ct.SR * ct.MAX_SECONDS // ct.BLOCK  # 437 blocks = 34.96 s
    t_min, t_max = block * 2, block * s_max  # 160 ms .. 34.96 s (the std needs n - 1 > 0)
    blocks = Dim("blocks", min=2, max=s_max)
    with torch.no_grad():
        audio = torch.randn(block * 25)
        ep_enc = texport(timed, (audio,), dynamic_shapes=({0: block * blocks},), strict=False)
        kv, ctc, bnd = timed(audio)
        assert kv.shape[2] == 25 == ct.s_of(audio.shape[0]), kv.shape
        assert ctc.shape[0] == 25 and bnd.shape == (25 * 8, 2), (ctc.shape, bnd.shape)
        ep_dec = texport(dec, (torch.tensor([[7]]), torch.tensor([0]), kv),
                         dynamic_shapes=(None, None, {2: Dim("S", min=2, max=s_max)}), strict=False)

    consts = constants(ct, model, variant, kv, ctc.shape[1])

    edge = to_edge_transform_and_lower({"encode": ep_enc, "decode": ep_dec},
                                       partitioner=[XnnpackPartitioner()], constant_methods=consts)
    # alloc_graph_input=False: decode's cross_kv (up to ~14 MB at 35 s) is read where the caller holds it, not copied
    # into the program's arena on every token.
    program = edge.to_executorch(ExecutorchBackendConfig(memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False)))
    out_path = Path(out_dir) / variant["file"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(program.buffer)
    return str(out_path)
