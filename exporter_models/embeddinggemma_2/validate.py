"""Generate fixtures, check loaded PTEs and export the smaller vision experiment."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from transformers import AutoProcessor

from _model import REVISION, SOURCE, Embed, EncodeAudio, EncodeVision, load_model

MEDIA_IDS = {"image": 258880, "audio": 258881, "video": 258884}
ATOL = 1e-4


def audio_clip(path):
    decoded = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-t", "4", "-ac", "1",
        "-ar", "16000", "-f", "f32le", "-",
    ])
    return np.frombuffer(decoded, dtype="<f4").copy()


def video_frames(path):
    with tempfile.TemporaryDirectory() as temp:
        subprocess.run([
            "ffmpeg", "-v", "error", "-i", str(path), "-vf", "fps=1",
            "-frames:v", "3", str(Path(temp) / "%02d.png"),
        ], check=True)
        return np.stack([np.asarray(Image.open(frame).convert("RGB")) for frame in sorted(Path(temp).glob("*.png"))])


def assert_close(label, actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"{label}: mismatch {actual.shape}/{actual.dtype} vs {expected.shape}/{expected.dtype}")
    maximum = (actual - expected).abs().max().item()
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=ATOL, msg=f"{label}, max abs {maximum:.6g}")
    print(f"{label}: max_abs={maximum:.6g}", flush=True)


def fill_media(target, ids, kind, encoded):
    tokens = torch.cat([features[valid.bool()] for features, valid in encoded])
    index = ids == MEDIA_IDS[kind]
    if int(index.sum()) != len(tokens):
        raise ValueError(f"{kind}: {int(index.sum())} placeholders, {len(tokens)} valid soft tokens")
    target[index] = tokens


def write_case(root, name, ids, mask, media, reference):
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    ids.numpy().tofile(path / "ids")
    mask.numpy().tofile(path / "mask")
    reference.numpy().tofile(path / "reference")
    with (path / "stages.txt").open("w") as manifest:
        for i, (kind, inputs) in enumerate(media):
            print(kind, file=manifest)
            for j, tensor in enumerate(inputs):
                tensor.numpy().tofile(path / f"{i}.{j}")


@torch.inference_mode()
def prepare(root, image_path, audio_path, video_path, vision_soft_tokens=140):
    root.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(SOURCE, revision=REVISION)
    model = load_model()
    embed = Embed(model)
    patches_per_token = model.config.vision_config.pooling_kernel_size**2
    vision = EncodeVision(model, vision_soft_tokens * patches_per_token)
    audio = EncodeAudio(model, 1120)
    image = Image.open(image_path).convert("RGB")
    wave = audio_clip(audio_path)
    frames = video_frames(video_path)
    cases = {
        "text": {"text": "title: _ | text: A cat curled up asleep on a chair."},
        "code": {"text": "title: _ | text: def median(xs): return sorted(xs)[len(xs) // 2]"},
        "image": {"images": image},
        "audio": {"audio": wave},
        "video": {"videos": [frames]},
        "mixed": {
            "text": "title: _ | text: <|image|> Speech <|audio|> Footage <|video|>",
            "images": image, "audio": wave, "videos": [frames],
        },
    }
    for name, inputs in cases.items():
        batch = processor(
            **inputs, return_tensors="pt",
            images_kwargs={"max_soft_tokens": vision_soft_tokens},
            videos_kwargs={"max_soft_tokens": vision_soft_tokens, "do_sample_frames": False},
            audio_kwargs={"sampling_rate": 16000},
        )
        model_inputs = {k: v for k, v in batch.items() if k != "mm_token_type_ids"}
        reference_hidden = model(**model_inputs).last_hidden_state
        weights = batch.attention_mask.unsqueeze(-1).float()
        reference = F.normalize((reference_hidden * weights).sum(1) / weights.sum(1), dim=-1)

        ids = batch.input_ids.contiguous()
        mask = batch.attention_mask.to(torch.int32).contiguous()
        aligned = torch.zeros((*ids.shape, 512))
        media = []
        for kind, pixels, positions in (
            ("image", "pixel_values", "image_position_ids"),
            ("video", "pixel_values_videos", "video_position_ids"),
        ):
            if pixels in batch:
                frames_in = [(p[None].contiguous(), xy[None].contiguous()) for p, xy in zip(batch[pixels], batch[positions])]
                fill_media(aligned, ids, kind, [vision(*tensors) for tensors in frames_in])
                media.extend((kind, tensors) for tensors in frames_in)
        if "input_features" in batch:
            pad = 1120 - batch.input_features.shape[1]
            tensors = (
                F.pad(batch.input_features, (0, 0, 0, pad)).contiguous(),
                F.pad(batch.input_features_mask.to(torch.int32), (0, pad)).contiguous(),
            )
            fill_media(aligned, ids, "audio", [audio(*tensors)])
            media.append(("audio", tensors))
        assert_close(f"{name} adapter vs eager", embed(ids, mask, aligned), reference)
        write_case(root, name, ids, mask, media, reference)

    # Exercise short sequences, padding, the sliding window and the upper bound.
    for name, size in (("min", 2), ("max", 1024)):
        words = batch.input_ids[batch.input_ids < 100000].flatten()
        ids = words.repeat((size + len(words) - 1) // len(words))[:size].reshape(1, size).contiguous()
        mask = torch.ones_like(ids, dtype=torch.int32)
        if name == "max":
            mask[0, -11:] = 0
            ids[0, -11:] = 0
        hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
        reference = F.normalize((hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True), dim=-1)
        assert_close(f"{name} adapter vs eager", embed(ids, mask, torch.zeros((1, size, 512))), reference)
        write_case(root, name, ids, mask, [], reference)


def read(path, dtype, shape):
    return torch.from_numpy(np.fromfile(path, dtype=dtype).reshape(shape))


def check_metadata(program, methods):
    scalar_types = {"int32": 3, "int64": 4, "float32": 6}
    for name, spec in methods.items():
        meta = program.metadata(name)
        for label, count, get_tensor in (
            ("inputs", meta.num_inputs(), meta.input_tensor_meta),
            ("outputs", meta.num_outputs(), meta.output_tensor_meta),
        ):
            actual = [(list(get_tensor(i).sizes()), get_tensor(i).dtype()) for i in range(count)]
            expected = [(tensor.shape, scalar_types[tensor.dtype]) for tensor in getattr(spec, label)]
            if actual != expected:
                raise AssertionError(f"{name} {label}: {actual} vs {expected}")


def vision_variant(soft_tokens):
    from exporter import registry

    spec = registry.load("embeddinggemma_2", backend="xnnpack")
    variant = spec.default_variant()
    vision = variant.methods["encode_vision"]
    for tensor in vision.inputs:
        tensor.shape[1] = soft_tokens * 9
    for tensor in vision.outputs:
        tensor.shape[1] = soft_tokens
    return spec, variant


def export_vision70(output_dir):
    from exporter import registry
    from exporter.pipeline import export_variant

    spec, variant = vision_variant(70)
    variant.file = "embeddinggemma_2_fp32_xnnpack_vision70.pte"
    script = registry.export_script_path("embeddinggemma_2", "xnnpack")
    export_variant(spec, variant, export_script=str(script), output_dir=str(output_dir))


def check(pte, root, vision_soft_tokens=140):
    from executorch.runtime import Runtime

    program = Runtime.get().load_program(str(pte))
    tensor_methods = {"forward", "encode_vision", "encode_audio"}
    expected_methods = tensor_methods | {"get_model_schema"}
    if program.method_names != expected_methods:
        raise AssertionError(f"Unexpected PTE methods: {program.method_names}")
    (schema,) = program.load_method("get_model_schema").execute(())
    assert json.loads(schema) == json.loads(Path(__file__).with_name("schema.json").read_text())
    _, variant = vision_variant(vision_soft_tokens)
    check_metadata(program, variant.methods)
    vision_inputs = variant.methods["encode_vision"].inputs
    print("PTE method schema, shapes and dtypes match", flush=True)
    methods = {name: program.load_method(name) for name in sorted(tensor_methods)}
    for path in sorted(root.iterdir()):
        ids = read(path / "ids", "<i8", (1, -1))
        mask = read(path / "mask", "<i4", ids.shape)
        aligned = torch.zeros((*ids.shape, 512))
        encoded = {kind: [] for kind in MEDIA_IDS}
        for i, kind in enumerate((path / "stages.txt").read_text().splitlines()):
            if kind == "audio":
                inputs = (read(path / f"{i}.0", "<f4", (1, 1120, 128)), read(path / f"{i}.1", "<i4", (1, 1120)))
                outputs = methods["encode_audio"].execute(inputs)
            else:
                inputs = (
                    read(path / f"{i}.0", "<f4", vision_inputs[0].shape),
                    read(path / f"{i}.1", "<i8", vision_inputs[1].shape),
                )
                outputs = methods["encode_vision"].execute(inputs)
            encoded[kind].append(tuple(t.clone() for t in outputs))
        for kind, outputs in encoded.items():
            if outputs:
                fill_media(aligned, ids, kind, outputs)
        (actual,) = methods["forward"].execute((ids, mask, aligned))
        assert_close(f"{path.name} PTE vs eager", actual, read(path / "reference", "<f4", (1, 768)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("fixtures", type=Path)
    build.add_argument("image", type=Path)
    build.add_argument("audio", type=Path)
    build.add_argument("video", type=Path)
    verify = commands.add_parser("check")
    verify.add_argument("pte", type=Path)
    verify.add_argument("fixtures", type=Path)
    for command in (build, verify):
        command.add_argument("--vision-soft-tokens", type=int, choices=(70, 140), default=140)
    experiment = commands.add_parser("export-vision70")
    experiment.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.fixtures, args.image, args.audio, args.video, args.vision_soft_tokens)
    elif args.command == "check":
        check(args.pte, args.fixtures, args.vision_soft_tokens)
    else:
        export_vision70(args.output_dir)
