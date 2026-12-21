from pathlib import Path

import numpy as np
import torch

from .blazeface import BlazeFace


def load_detector(size):
    if size == "short":
        from .short_range import load_short_range

        return load_short_range()

    if size not in (None, "back"):
        raise ValueError(f"Unknown BlazeFace size: {size}")
    root = Path(__file__).parent
    model = BlazeFace(back_model=True)
    model.load_weights(str(root / "blazefaceback.pth"))
    anchors = torch.tensor(np.load(root / "anchorsback.npy"), dtype=torch.float32)
    return model.eval(), anchors
