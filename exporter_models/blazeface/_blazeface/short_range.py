"""Load Google's short-range FP16 checkpoint into the front-camera backbone."""

import hashlib
from urllib.request import urlopen

import torch

from .blazeface import BlazeFace

URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
SHA256 = "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f"


def load_short_range():
    from ai_edge_litert.interpreter import Interpreter

    with urlopen(URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected BlazeFace Short Range checkpoint digest")

    interpreter = Interpreter(model_content=data)
    indices = {t["name"]: t["index"] for t in interpreter.get_tensor_details()}

    def tensor(name):
        return torch.from_numpy(interpreter.get_tensor(indices[name])).float()

    model = BlazeFace(back_model=False)
    # The two feature maps have stride 8 and 16. Each BlazeBlock consists
    # of a depthwise convolution followed by a pointwise convolution.
    layers = ["conv2d"]
    for i in range(16):
        layers.extend(
            [f"depthwise_conv2d_{i}" if i else "depthwise_conv2d", f"conv2d_{i + 1}"]
        )
    layers.extend(
        ["classificator_8", "classificator_16", "regressor_8", "regressor_16"]
    )
    modules = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    with torch.no_grad():
        for layer, module in zip(layers, modules, strict=True):
            kernel = tensor(f"{layer}/Kernel")
            # TFLite stores depthwise filters as 1HWC and regular filters as OHWI.
            order = (3, 0, 1, 2) if module.groups > 1 else (0, 3, 1, 2)
            module.load_state_dict(
                {"weight": kernel.permute(order), "bias": tensor(f"{layer}/Bias")}
            )

    anchors = torch.tensor(
        [
            ((x + 0.5) / grid, (y + 0.5) / grid, 1.0, 1.0)
            for grid, count in ((16, 2), (8, 6))
            for y in range(grid)
            for x in range(grid)
            for _ in range(count)
        ]
    )
    return model.eval(), anchors
