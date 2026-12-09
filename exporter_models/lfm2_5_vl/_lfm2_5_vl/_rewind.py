"""Position-indexed short convolutions for the ExecuTorch LFM2 export path."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
from executorch.examples.models.lfm2 import short_conv


def _read_and_write_history(history, values, pos, positions):
    previous = history.index_select(1, positions.clamp_min(0))
    previous = previous.masked_fill(positions.view(1, -1, 1, 1) < 0, 0)
    torch.ops.llama.update_cache(values.unsqueeze(2).contiguous(), history, pos.item())
    return previous.squeeze(2)


class PortableConvHistory(torch.nn.Module):
    """Keep side-effecting reads and writes in the same portable partition."""

    def forward(self, history, values, pos, positions):
        return _read_and_write_history(history, values, pos, positions)


@contextmanager
def position_short_convolutions(
    max_context_len: int, *, mlx: bool = False, vulkan: bool = False,
):
    # EXPORT PATCH: upstream ShortConvBlock ignores ForwardOptions, so its
    # rolling state cannot follow a runner that reuses an earlier position.
    class PositionShortConvBlock(short_conv.ShortConvBlock):
        def __init__(self, dim, hidden_dim, norm_eps):
            super().__init__(dim, hidden_dim, norm_eps)
            # The upstream loader constructs the weights on meta, then
            # assigns the checkpoint. History is allocated by the recipe.
            shape = (1, 1, max_context_len, dim) if mlx else (1, max_context_len, 1, dim)
            self.conv.register_buffer("conv_history", torch.zeros(shape, device="cpu"), persistent=False)
            if vulkan:
                self.history = PortableConvHistory()

        def forward(self, x, freqs_cos=None, freqs_sin=None, attn_options=None):
            conv = self.conv
            h = self.attention_norm(x)
            bx = conv.B_proj(h) * conv.x_proj(h)
            pos = attn_options["input_pos"][0]
            offsets = torch.arange(1 - conv.L_cache, 0, device=pos.device)
            positions = pos + offsets
            if mlx:
                torch.ops.mlx.kv_cache_update(conv.conv_history, bx.unsqueeze(1), pos.item())
                previous = conv.conv_history.index_select(2, positions.clamp_min(0)).squeeze(1)
                previous = previous.masked_fill(positions.view(1, -1, 1) < 0, 0)
            elif vulkan:
                previous = self.history(conv.conv_history, bx, pos, positions)
            else:
                previous = _read_and_write_history(conv.conv_history, bx, pos, positions)
            padded = torch.cat((previous, bx), dim=1).transpose(1, 2)
            result = conv.conv(padded) * conv.C_proj(h).transpose(1, 2)
            h = x + conv.out_proj(result.transpose(1, 2).contiguous())
            return h + self.feed_forward(self.ffn_norm(h)), None

    with patch.object(short_conv, "ShortConvBlock", PositionShortConvBlock):
        yield
