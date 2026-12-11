from transformers import AutoProcessor
import numpy as np
import torch

# log10 of Whisper's 1e-10 clamp: what a frame of its zero padding comes out as.
_LOG10_FLOOR = -10.0
_LN10 = float(np.log(10.0))


class ProcessorTorchModule(torch.nn.Module):
    """Whisper's log-mel spectrogram, matching openai/whisper and the HF feature extractor.

    Whisper zero-pads the audio to 30 s, takes an STFT, and computes log10 of the
    mel-filtered power. This module runs the STFT over the real audio only, so shorter
    audio costs less, and fills the remaining frames with what Whisper's padding gives.
    """

    def __init__(self, processor: AutoProcessor, normalize_peak: bool = False):
        super().__init__()
        # For fp16 compute: the power spectrum of quiet audio underflows fp16, so scale the
        # waveform to unit peak first and take the scale back out in the log domain.
        self.normalize_peak = normalize_peak
        self.feature_extractor = processor.feature_extractor  # type: ignore
        self.n_fft = self.feature_extractor.n_fft
        self.hop_length = self.feature_extractor.hop_length
        self.n_mels = self.feature_extractor.feature_size
        self.n_frames = self.feature_extractor.nb_max_frames
        self.sampling_rate = self.feature_extractor.sampling_rate

        # [n_freqs, n_mels]. Built explicitly in fp32 here and below: under an fp16/bf16
        # default dtype the cos/sin of 2 * pi * k * n / n_fft come out wrong.
        mel_filters = torch.from_numpy(self.feature_extractor.mel_filters).float()
        self.register_buffer("mel_filters", mel_filters)

        # STFT as a conv1d over precomputed kernels, so every backend can delegate it.
        # Real and imaginary rows are two contiguous blocks, sliced apart in forward()
        # instead of reduced with sum(), which no backend delegates.
        hann_window = torch.hann_window(self.n_fft, dtype=torch.float32)
        k = torch.arange(self.n_fft // 2 + 1, dtype=torch.float64).view(-1, 1)
        n = torch.arange(self.n_fft, dtype=torch.float64).view(1, -1)
        cos_kernel = torch.cos(2 * np.pi * k * n / self.n_fft).float() * hann_window
        sin_kernel = -torch.sin(2 * np.pi * k * n / self.n_fft).float() * hann_window
        stft_kernel = torch.cat([cos_kernel, sin_kernel], dim=0).unsqueeze(1)
        self.register_buffer("stft_kernel", stft_kernel.contiguous())

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        half = self.n_fft // 2
        if self.normalize_peak:
            peak = torch.clamp(waveform.abs().max(), min=1e-4)
            waveform = waveform / peak
        x = waveform.view(1, 1, -1)

        # The end gets Whisper's own zero padding to 30 s, n_fft // 2 more than the STFT
        # centering needs so the frames that straddle the end of the audio are computed.
        # The start is zero-padded where Whisper reflects: that changes only the first two
        # frames (feature error ~2e-3, no change in WER), and flip() splits partitions.
        x = torch.nn.functional.pad(x, (half, 2 * half), mode="constant", value=0)

        # [1, 2 * n_freqs, time_frames]
        stft = torch.nn.functional.conv1d(x, self.stft_kernel, stride=self.hop_length)

        n_freqs = self.n_fft // 2 + 1
        real = stft[:, :n_freqs, :]
        imag = stft[:, n_freqs:, :]
        power = (real * real + imag * imag).view(n_freqs, -1)

        mel_spec = self.mel_filters.T @ power
        # Natural log throughout; the log10 scaling is folded into the constants below.
        log_mel = torch.log(torch.clamp(mel_spec, min=1e-10))
        if self.normalize_peak:
            log_mel = torch.clamp(log_mel + 2.0 * torch.log(peak), min=_LOG10_FLOOR * _LN10)
        # Before the padding: equal, since nothing is below the padding value, and taken
        # here the max does not split the padding off into its own partition.
        floor = log_mel.max() - 8.0 * _LN10

        # Frames past the audio are Whisper's zero padding. Static over-pad then static
        # slice: CoreML cannot lower a dynamic padding amount on a 2-D tensor.
        log_mel = torch.nn.functional.pad(log_mel, (0, self.n_frames), mode="constant", value=_LOG10_FLOOR * _LN10)
        log_mel = log_mel[:, : self.n_frames]

        # https://github.com/openai/whisper/blob/c0d2f624c09dc18e709e37c2ad90c039a4eb72a2/whisper/audio.py#L155
        log_mel = torch.maximum(log_mel, floor)
        return log_mel * (1.0 / (4.0 * _LN10)) + 1.0
