"""Export adapters for Google's Apache-2.0 EmbeddingGemma 2 checkpoint."""

import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from _preprocess import PrepareAudio, PrepareVision

SOURCE = "google/embeddinggemma-2"
REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"


def load_model():
    from transformers import EmbeddingGemma2Model

    return EmbeddingGemma2Model.from_pretrained(
        SOURCE, revision=REVISION, dtype=torch.float32, attn_implementation="eager"
    ).eval()


def additive_mask(valid, like):
    return torch.where(valid, 0.0, torch.finfo(like.dtype).min).to(like.dtype)


class Embed(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.language = model.language_model
        self.media_ids = (
            model.config.image_token_id,
            model.config.video_token_id,
            model.config.audio_token_id,
        )

    def mask(self, valid, like):
        return additive_mask(valid, like)

    def pool(self, hidden, attention_mask):
        weights = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
        return F.normalize(pooled, dim=-1)

    def forward(self, input_ids, attention_mask, media_embeddings):
        is_media = (input_ids == self.media_ids[0]) | (input_ids == self.media_ids[1])
        is_media = is_media | (input_ids == self.media_ids[2])
        text = self.language.embed_tokens(input_ids.masked_fill(is_media, self.language.padding_idx))
        embeddings = torch.where(is_media.unsqueeze(-1), media_embeddings, text)
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        valid = attention_mask[:, None, None, :].ne(0)
        local = (positions[:, None] - positions[None, :]).abs() <= self.language.config.sliding_window
        masks = {
            "full_attention": self.mask(valid, embeddings),
            "sliding_attention": self.mask(valid & local, embeddings),
        }
        hidden = self.language(
            inputs_embeds=embeddings, attention_mask=masks, position_ids=positions.unsqueeze(0)
        ).last_hidden_state
        return self.pool(hidden, attention_mask)


class EncodeVision(nn.Module):
    def __init__(self, model, patches):
        super().__init__()
        self.vision = model.vision_tower
        self.project = model.embed_vision
        self.kernel = self.vision.config.pooling_kernel_size
        self.register_buffer("slots", torch.arange(patches // self.kernel**2))

    def forward(self, pixel_values, position_ids):
        padding = (position_ids == -1).all(dim=-1)
        vision = self.vision
        hidden = vision.patch_embedder(pixel_values, position_ids, padding)
        rotary = vision.encoder.rotary_emb(hidden, position_ids)
        mask = additive_mask(~padding[:, None, None, :], hidden)
        for layer in vision.encoder.layers:
            hidden = layer(hidden, attention_mask=mask, position_embeddings=rotary, position_ids=position_ids)
        return self.pool(hidden, position_ids, padding)

    def pool(self, hidden, position_ids, padding):
        # Match upstream spatial pooling, retaining the padded output slots. A
        # comparison against all slot IDs replaces one_hot, and does not index
        # by a data-dependent mask inside the graph.
        xy = position_ids.clamp(min=0)
        width = xy[..., 0].amax(dim=-1, keepdim=True) + 1
        cells = torch.div(xy, self.kernel, rounding_mode="floor")
        index = cells[..., 0] + (width // self.kernel) * cells[..., 1]
        weights = (index.unsqueeze(-1) == self.slots) & ~padding.unsqueeze(-1)
        pooled = weights.transpose(1, 2).to(hidden.dtype) @ hidden
        pooled = pooled * (self.vision.pooler.root_hidden_size / self.kernel**2)
        return self.project(pooled), weights.any(dim=1).to(torch.int32)


class EncodeAudio(nn.Module):
    def __init__(self, model, frames):
        super().__init__()
        self.audio = model.audio_tower
        self.project = model.embed_audio
        config = self.audio.config
        chunk = config.attention_chunk_size
        left = config.attention_context_left - 1
        right = config.attention_context_right
        tokens = (frames + 3) // 4
        blocks = (tokens + chunk - 1) // chunk
        starts = torch.arange(blocks) * chunk
        keys = starts[:, None] + torch.arange(-left, chunk + right)
        queries = starts[:, None] + torch.arange(chunk)
        distance = queries[:, :, None] - keys[:, None, :]
        allowed = ((distance >= 0) & (distance < left)) | ((distance < 0) & (-distance < right))
        allowed = allowed & (keys[:, None, :] >= 0) & (keys[:, None, :] < tokens)
        allowed = allowed & (queries[:, :, None] < tokens)
        self.register_buffer("keys", keys.clamp(min=0, max=tokens - 1).flatten())
        self.register_buffer("allowed", allowed)

    def forward(self, input_features, input_features_mask):
        audio = self.audio
        hidden, valid = audio.subsample_conv_projection(input_features, input_features_mask.ne(0))
        rotary = audio.rel_pos_enc(hidden)
        valid_keys = valid.to(torch.int32).index_select(1, self.keys).ne(0)
        valid_keys = valid_keys.reshape(1, self.allowed.shape[0], 1, self.allowed.shape[2])
        blocked_mask = ~(valid_keys & self.allowed).unsqueeze(1)
        for layer in audio.layers:
            hidden = layer(hidden, attention_mask=blocked_mask, position_embeddings=rotary)
        return self.project(audio.output_proj(hidden)), valid.to(torch.int32)


def capture(variant, prepare=None, *, backbone_encoder=Embed):
    model = load_model()
    methods = variant["methods"]
    vision_patches = methods["encode_vision"]["inputs"][0]["shape"][1]
    audio_frames = methods["encode_audio"]["inputs"][0]["shape"][1]
    max_tokens = methods["forward"]["inputs"][0]["shape"][1]
    tokens = torch.export.Dim("tokens", min=2, max=max_tokens)
    wrappers = {
        "forward": backbone_encoder(model),
        "encode_vision": EncodeVision(model, vision_patches),
        "encode_audio": EncodeAudio(model, audio_frames),
    }
    if "preprocess_vision" in methods:
        wrappers["preprocess_vision"] = PrepareVision(vision_patches)
    if "preprocess_audio" in methods:
        wrappers["preprocess_audio"] = PrepareAudio(audio_frames)
    for name, wrapper in wrappers.items():
        if prepare is not None and not name.startswith("preprocess_"):
            prepare(name, wrapper)
        inputs = []
        for spec in methods[name]["inputs"]:
            shape = list(spec["shape"])
            if name == "forward":
                shape[1] = 32
            inputs.append(torch.ones(shape, dtype=getattr(torch, spec["dtype"])))
        if name == "preprocess_vision":
            inputs[1] = torch.tensor([336, 480], dtype=torch.int32)
        dynamic = ({1: tokens}, {1: tokens}, {1: tokens}) if name == "forward" else None
        print(f"Capturing {name}", flush=True)
        yield name, torch.export.export(wrapper.eval(), tuple(inputs), dynamic_shapes=dynamic)


def write_program(program, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pte.tmp", delete=False) as file:
        temp_path = Path(file.name)
        try:
            program.write_to_file(file)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
    try:
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
