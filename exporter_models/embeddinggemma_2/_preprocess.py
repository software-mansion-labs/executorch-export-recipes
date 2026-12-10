"""Tensor frontends for the fused EmbeddingGemma 2 program."""

import math
import warnings

import torch
from torch import nn
from torch.nn import functional as F


class PrepareVision(nn.Module):
    """Pack resized RGB pixels into the encoder's padded 16×16 patches."""

    def __init__(self, patches):
        super().__init__()
        self.register_buffer("slots", torch.arange(patches))
        self.register_buffer("offsets", torch.arange(16))
        self.register_buffer("channels", torch.arange(3))

    def forward(self, rgb, size):
        height, width = size.to(torch.int64).unbind()
        columns = width // 16
        x = self.slots % columns
        y = self.slots // columns
        valid = y < height // 16
        rows = y[:, None, None] * 16 + self.offsets[None, :, None]
        cols = x[:, None, None] * 16 + self.offsets[None, None, :]
        offsets = (rows * width + cols)[..., None] + self.channels * (height * width)
        indices = offsets.clamp(max=rgb.shape[1] - 1).flatten()
        patches = rgb.index_select(1, indices).reshape(1, self.slots.numel(), 768)
        patches = torch.where(valid[None, :, None], patches, 0)
        positions = torch.stack((x, y), dim=-1)
        return patches, torch.where(valid[:, None], positions, -1).unsqueeze(0)


class PrepareAudio(nn.Module):
    """Compute the Gemma HTK log-mel features and frame mask from padded PCM."""

    def __init__(self, frames):
        super().__init__()
        from transformers.audio_utils import mel_filter_bank

        self.frames = frames
        sample = torch.arange(320, dtype=torch.float64)
        frequency = torch.arange(257, dtype=torch.float64)
        phase = 2 * math.pi * sample * frequency[:, None] / 512
        window = (0.5 - 0.5 * torch.cos(2 * math.pi * sample / 320)).float()
        self.register_buffer("dft", torch.cat((phase.cos(), -phase.sin())).float() * window)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            filters = mel_filter_bank(257, 128, 0, 8000, 16000, norm=None, mel_scale="htk")
        self.register_buffer("mel", torch.from_numpy(filters.T.copy()).float())
        self.register_buffer("frame_ends", torch.arange(1, frames + 1, dtype=torch.int32) * 160)

    def forward(self, pcm, samples):
        windows = F.pad(pcm, (160, 0)).unfold(-1, 320, 160)[:, : self.frames]
        real, imaginary = F.linear(windows, self.dft).split(257, dim=-1)
        magnitude = (real.square() + imaginary.square()).sqrt()
        log_mel = (F.linear(magnitude, self.mel) + 0.001).log()
        valid = self.frame_ends[None, :] < samples[:, None]
        return torch.where(valid[:, :, None], log_mel, 0), valid.to(torch.int32)
