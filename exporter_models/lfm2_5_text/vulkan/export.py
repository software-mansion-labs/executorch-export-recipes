import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_MODEL_DIR = _HERE.parent


def _load_params():
    name = "lfm2_5_text_vulkan_params"
    spec = importlib.util.spec_from_file_location(name, _MODEL_DIR / "_params.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def export(config: dict, out_dir: str) -> str:
    from unittest.mock import patch

    from executorch.examples.models.llama import export_llama_lib
    from executorch.extension.llm.export.config.llm_config import (
        DtypeOverride, LlmConfig, ModelType,
    )

    p = _load_params()
    size = config.get("size") or "2_6b"
    spec = p.SIZES[size]

    # Resolve before the chdir below: export_llama writes output_name relative
    # to the cwd, so a relative --output-dir would land in the temp dir.
    out_dir = Path(out_dir).resolve()
    out_path = str(out_dir / config["variant"]["file"])
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(spec["params"], f)
        params_path = f.name

    cfg = LlmConfig()
    cfg.base.model_class = ModelType(spec["model_class"])
    cfg.base.params = params_path
    support = None
    if "source" in spec:
        support_spec = importlib.util.spec_from_file_location(
            "lfm2_5_text_checkpoint", _MODEL_DIR / "_checkpoint.py"
        )
        support = importlib.util.module_from_spec(support_spec)
        support_spec.loader.exec_module(support)
        cfg.base.checkpoint, source = support.resolve(spec, size)
        support.write_assets(source, out_dir, size)
    # Runner constants come from the config -- the single source of truth.
    # export_llama derives the rest (vocab) from params.
    consts = config["variant"].get("constants", {})
    cfg.base.metadata = json.dumps(
        {k: consts[k] for k in ("get_bos_id", "get_eos_ids") if k in consts}
    )
    if support is not None:
        cfg.base.metadata = support.metadata(config["variant"])
    cfg.model.use_kv_cache = True
    cfg.model.use_sdpa_with_kv_cache = True
    cfg.model.enable_dynamic_shape = True
    # Vulkan requires an fp32 export graph; GPU compute is lowered to fp16 below.
    cfg.model.dtype_override = DtypeOverride.fp32
    cfg.quantization.qmode = "8da4w"
    cfg.quantization.group_size = 64
    cfg.quantization.embedding_quantize = "4,64"
    cfg.backend.vulkan.enabled = True
    # fp16 halves tool-prompt prefill time on the tested Mali-G77.
    cfg.backend.vulkan.force_fp16 = True
    cfg.export.max_seq_length = consts["get_max_seq_len"]
    cfg.export.max_context_length = consts["get_max_context_len"]
    cfg.export.output_name = out_path

    rewind_spec = importlib.util.spec_from_file_location(
        "lfm2_5_text_rewind", _MODEL_DIR / "_rewind.py"
    )
    rewind = importlib.util.module_from_spec(rewind_spec)
    rewind_spec.loader.exec_module(rewind)

    original_partitioner = export_llama_lib.get_vulkan_partitioner

    def get_vulkan_partitioner(*args, **kwargs):
        # The Vulkan delegate may prepack this mutable buffer as a tensor
        # reference, which its standalone update_cache kernel cannot update.
        partitioner = original_partitioner(*args, **kwargs)
        partitioner.nn_module_blocklist = (partitioner.nn_module_blocklist or set()) | {
            rewind.PortableConvHistory.__name__,
        }
        return partitioner

    cwd = os.getcwd()
    os.chdir(tempfile.gettempdir())
    try:
        with (
            rewind.position_short_convolutions(cfg.export.max_context_length, vulkan=True),
            patch.object(export_llama_lib, "get_vulkan_partitioner", get_vulkan_partitioner),
        ):
            export_llama_lib.export_llama(cfg)
    finally:
        os.chdir(cwd)
        os.unlink(params_path)
    return out_path
