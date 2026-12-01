"""Exercise LFM short-convolution history in eager and XNNPACK PTEs.

Run in an ExecuTorch export environment. No checkpoint is required.
"""

import argparse
from pathlib import Path
import sys

import torch
from executorch.runtime import Runtime
from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401
from executorch.examples.models.lfm2 import short_conv
from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner

ROOT = Path(__file__).resolve().parents[1] / "exporter_models"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--recipe", choices=("text", "vl", "audio"), default="text")
args = parser.parse_args()
sys.path.insert(0, str(ROOT / f"lfm3_{args.recipe}"))

from _lfm3.model import Lfm3TextConfig, ShortConv  # noqa: E402

if args.recipe != "audio":
    directory = ROOT / ("lfm2_5_vl/_lfm2_5_vl" if args.recipe == "vl" else "lfm2_5_text")
    sys.path.insert(0, str(directory))
    from _rewind import position_short_convolutions

CONTEXT = 64
DIM = 32


class Lfm25(torch.nn.Module):
    def __init__(self):
        super().__init__()
        with position_short_convolutions(CONTEXT):
            self.block = short_conv.ShortConvBlock(DIM, 64, 1e-5)

    def forward(self, x, input_pos):
        return self.block(x, attn_options={"input_pos": input_pos})[0]


class Lfm3(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = ShortConv(Lfm3TextConfig(
            hidden_size=DIM, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=1, num_key_value_heads=1, head_dim=DIM,
            vocab_size=128, layer_types=["conv"], sliding_window=16,
            conv_L_cache=7, rope_parameters={}, max_context_len=CONTEXT,
        ))

    def forward(self, x, input_pos):
        pos = input_pos[0].item()
        torch._check_is_size(pos)
        return self.block(x, pos)


def make_model(cls):
    torch.manual_seed(9)
    return cls().eval()


def export_factory(model, dtype):
    seq = torch.export.Dim("seq", min=1, max=CONTEXT)
    inputs = (torch.zeros(1, 8, DIM, dtype=dtype), torch.zeros(1, dtype=torch.long))
    program = torch.export.export(
        model, inputs, dynamic_shapes={"x": {1: seq}, "input_pos": None}, strict=True,
    )
    edge = to_edge_transform_and_lower(
        program, partitioner=[XnnpackPartitioner()],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    )
    data = edge.to_executorch().buffer

    def factory():
        loaded = Runtime.get().load_program(data)
        method = loaded.load_method("forward")

        def forward(x, pos):
            _ = loaded  # Hold the program alive for each execution.
            return method.execute([x.contiguous(), pos])[0].clone()

        return forward

    return factory


def check(make_runner, dtype, label):
    torch.manual_seed(21)
    sequence = torch.randn(1, CONTEXT, DIM, dtype=dtype)
    alternate = torch.randn(1, 7, DIM, dtype=dtype)
    wanted, actual = make_runner(), make_runner()

    def run(runner, x, start):
        return runner(x.contiguous(), torch.tensor([start])).clone()

    # Different prefill chunk sizes can change the GEMM accumulation order.
    tolerance = 2e-3 if dtype == torch.float16 else 1e-5

    def compare(result, expected):
        torch.testing.assert_close(result.float(), expected.float(),
                                   rtol=tolerance, atol=tolerance)

    one_shot = run(wanted, sequence, 0)
    chunked = torch.cat([
        run(actual, sequence[:, :2], 0),
        run(actual, sequence[:, 2:13], 2),
        run(actual, sequence[:, 13:14], 13),
        run(actual, sequence[:, 14:], 14),
    ], dim=1)
    compare(chunked, one_shot)

    # Replay with a different continuation after reaching the end of context.
    # Position 2 also exercises left zero padding when the kernel is wider.
    for prefix in (0, 2, 13):
        fresh = make_runner()
        if prefix:
            run(fresh, sequence[:, :prefix], 0)
        expected = run(fresh, alternate, prefix)
        compare(run(actual, alternate, prefix), expected)
        compare(run(actual, sequence[:, 48:49], prefix + 7),
                run(fresh, sequence[:, 48:49], prefix + 7))
        run(actual, sequence, 0)
    print("PASS:", label, flush=True)


def main():
    torch.set_num_threads(2)
    with torch.no_grad():
        models = (Lfm3,) if args.recipe == "audio" else (Lfm25, Lfm3)
        for cls in models:
            for dtype in (torch.float32, torch.float16):
                model = make_model(cls).to(dtype)
                if cls is Lfm3:
                    model.block.attn_impl = "llama"
                check(lambda: make_model(cls).to(dtype), dtype, f"{cls.__name__} eager {dtype}")
                check(export_factory(model, dtype), dtype, f"{cls.__name__} XNNPACK PTE {dtype}")


if __name__ == "__main__":
    main()
