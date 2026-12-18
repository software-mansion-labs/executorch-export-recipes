"""Export D1 Omni with XNNPACK."""

import sys
from pathlib import Path


def export(config: dict, out_dir: str) -> str:
    model_dir = str(Path(__file__).resolve().parent.parent)
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)

    from d1_omni import build

    return build("xnnpack", config, out_dir)
