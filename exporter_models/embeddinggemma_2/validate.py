"""Generate real-input fixtures and check loaded PTEs."""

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


def pack_vision_input(patches, positions):
    width, height = ((positions.amax(dim=1) + 1) * 16).flatten().tolist()
    patch_rows, patch_cols = height // 16, width // 16
    valid_patches = patches[:, :patch_rows * patch_cols]
    rgb = valid_patches.reshape(1, patch_rows, patch_cols, 16, 16, 3)
    packed = rgb.permute(0, 5, 1, 3, 2, 4).flatten()
    pixels = F.pad(packed, (0, 483840 - packed.numel())).unsqueeze(0)
    return pixels, torch.tensor([height, width], dtype=torch.int32)


def pack_audio_input(samples):
    pcm = F.pad(samples, (0, 179360 - samples.numel())).unsqueeze(0)
    return pcm, torch.tensor([samples.numel()], dtype=torch.int32)


def write_case(root, name, ids, mask, media, reference, *, raw_audio=None):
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
            if raw_audio is not None and kind != "video":
                raw = pack_audio_input(raw_audio) if kind == "audio" else pack_vision_input(*inputs)
                for j, tensor in enumerate(raw):
                    tensor.numpy().tofile(path / f"{i}.raw.{j}")


@torch.inference_mode()
def prepare(root, image_path, audio_path, video_path=None, vision_soft_tokens=70, *, raw_media=False):
    if raw_media and vision_soft_tokens != 70:
        raise ValueError("Raw media fixtures require the 70-token vision budget")
    root.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(SOURCE, revision=REVISION)
    model = load_model()
    embed = Embed(model)
    patches_per_token = model.config.vision_config.pooling_kernel_size**2
    vision = EncodeVision(model, vision_soft_tokens * patches_per_token)
    audio = EncodeAudio(model, 1120)
    image = Image.open(image_path).convert("RGB")
    wave = audio_clip(audio_path)
    raw_audio = torch.from_numpy(wave) if raw_media else None
    cases = {
        "text": {"text": "title: _ | text: A cat curled up asleep on a chair."},
        "code": {"text": "title: _ | text: def median(xs): return sorted(xs)[len(xs) // 2]"},
        "image": {"images": image},
        "audio": {"audio": wave},
        "mixed": {
            "text": "title: _ | text: <|image|> Speech <|audio|>",
            "images": image, "audio": wave,
        },
    }
    if video_path is not None:
        cases["video"] = {"videos": [video_frames(video_path)]}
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
        write_case(root, name, ids, mask, media, reference, raw_audio=raw_audio)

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


def check_frontends(pte, fixtures, audio_path):
    from executorch.runtime import Runtime

    program = Runtime.get().load_program(str(pte))
    image = fixtures / "image"
    patches = read(image / "0.0", "<f4", (1, 630, 768))
    positions = read(image / "0.1", "<i8", (1, 630, 2))
    pixels, size = pack_vision_input(patches, positions)
    actual_patches, actual_positions = program.load_method("preprocess_vision").execute((pixels, size))
    torch.testing.assert_close(actual_patches, patches, atol=0, rtol=0)
    torch.testing.assert_close(actual_positions, positions, atol=0, rtol=0)
    print("Vision patches and positions match exactly", flush=True)

    pcm, count = pack_audio_input(torch.from_numpy(audio_clip(audio_path)))
    actual_mel, actual_mask = program.load_method("preprocess_audio").execute((pcm, count))
    audio = fixtures / "audio"
    expected_mel = read(audio / "0.0", "<f4", (1, 1120, 128))
    expected_mask = read(audio / "0.1", "<i4", (1, 1120))
    torch.testing.assert_close(actual_mask, expected_mask, atol=0, rtol=0)
    torch.testing.assert_close(actual_mel, expected_mel, atol=0.01, rtol=0)
    cosine = F.cosine_similarity(actual_mel.double().flatten(), expected_mel.double().flatten(), dim=0)
    if cosine < 0.99999:
        raise AssertionError(f"Audio frontend cosine {cosine.item():.9f} is below 0.99999")
    print(f"Audio mask matches exactly, log-mel cosine {cosine.item():.9f}", flush=True)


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


def vision_variant(soft_tokens, backend):
    from exporter import registry

    spec = registry.load("embeddinggemma_2", backend=backend)
    variant = spec.default_variant()
    vision = variant.methods["encode_vision"]
    for tensor in vision.inputs:
        tensor.shape[1] = soft_tokens * 9
    for tensor in vision.outputs:
        tensor.shape[1] = soft_tokens
    return variant


def load_programs(path, variant):
    from executorch.runtime import Runtime

    groups = [(path, variant.methods, variant.methods)]
    if path.is_dir():
        components = variant.components
        if "encoders" in components:
            groups = [
                (path / components["backbone"], variant.methods, ("forward",)),
                (path / components["encoders"], variant.methods, ("encode_vision", "encode_audio")),
            ]
        else:
            groups = [
                (path / filename, {name: variant.methods[name]}, (name,))
                for name, filename in components.items()
            ]
    programs = {}
    for component, specs, routed_methods in groups:
        program = Runtime.get().load_program(str(component))
        expected = set(specs)
        if "forward" in specs:
            expected.add("get_model_schema")
        if program.method_names != expected:
            raise AssertionError(f"{component}: unexpected PTE methods {program.method_names}")
        if "forward" in specs:
            (schema,) = program.load_method("get_model_schema").execute(())
            expected_schema = json.loads(Path(__file__).with_name("schema.json").read_text())
            for dim, spec in zip(expected_schema["forward"]["inputs"], specs["forward"].inputs):
                dim["shape"][1]["range"]["max"] = spec.shape[1]
            assert json.loads(schema) == expected_schema
        check_metadata(program, specs)
        programs.update({name: program for name in routed_methods})
    return programs


def run_fixture(path, programs, specs):
    ids = read(path / "ids", "<i8", (1, -1))
    mask = read(path / "mask", "<i4", ids.shape)
    aligned = torch.zeros((*ids.shape, 512))
    encoded = {kind: [] for kind in MEDIA_IDS}
    for i, kind in enumerate((path / "stages.txt").read_text().splitlines()):
        name = "encode_audio" if kind == "audio" else "encode_vision"
        position_dtype = "<i4" if kind == "audio" else "<i8"
        data, positions = specs[name].inputs
        inputs = (
            read(path / f"{i}.0", "<f4", data.shape),
            read(path / f"{i}.1", position_dtype, positions.shape),
        )
        outputs = programs[name].load_method(name).execute(inputs)
        encoded[kind].append(tuple(t.clone() for t in outputs))
    for kind, outputs in encoded.items():
        if outputs:
            fill_media(aligned, ids, kind, outputs)
    (actual,) = programs["forward"].load_method("forward").execute((ids, mask, aligned))
    return actual


def check(pte, root, vision_soft_tokens=None, compare_pte=None, backend="xnnpack"):
    from exporter.spec import load_spec_file

    if pte.is_dir() and backend == "xnnpack":
        variant = load_spec_file(Path(__file__).parent / "xnnpack" / "config.split.json").default_variant()
        if vision_soft_tokens not in (None, 70):
            raise ValueError("Split vision components use the 70-token budget")
    else:
        variant = vision_variant(vision_soft_tokens or 70, backend)
    programs = load_programs(pte, variant)
    baseline = load_programs(compare_pte, variant) if compare_pte else None
    print("PTE method schema, shapes and dtypes match", flush=True)
    failed = []
    for path in sorted(root.iterdir()):
        actual = run_fixture(path, programs, variant.methods)
        if baseline is not None:
            original = run_fixture(path, baseline, variant.methods)
            torch.testing.assert_close(actual, original, rtol=0, atol=0)
            print(f"{path.name} matches the comparison PTE exactly", flush=True)
        reference = read(path / "reference", "<f4", (1, 768))
        cosine = F.cosine_similarity(actual.double(), reference.double()).item()
        print(f"{path.name} cosine vs eager: {cosine:.9f}", flush=True)
        try:
            assert_close(f"{path.name} PTE vs eager", actual, reference)
        except AssertionError as error:
            print(error, flush=True)
            failed.append(path.name)
    if failed:
        raise AssertionError(f"Strict eager parity failed for {', '.join(failed)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("fixtures", type=Path)
    build.add_argument("image", type=Path)
    build.add_argument("audio", type=Path)
    build.add_argument("video", type=Path, nargs="?")
    build.add_argument("--raw-media", action="store_true", help="Include inputs for the fused preprocessing methods")
    verify = commands.add_parser("check")
    verify.add_argument("pte", type=Path)
    verify.add_argument("fixtures", type=Path)
    frontends = commands.add_parser("check-frontends")
    frontends.add_argument("pte", type=Path)
    frontends.add_argument("fixtures", type=Path)
    frontends.add_argument("audio", type=Path)
    build.add_argument("--vision-soft-tokens", type=int, choices=(70, 140), default=70)
    verify.add_argument("--vision-soft-tokens", type=int, choices=(70, 140))
    verify.add_argument("--compare-pte", type=Path)
    verify.add_argument("--backend", choices=("xnnpack", "coreml", "mlx"), default="xnnpack")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.fixtures, args.image, args.audio, args.video, args.vision_soft_tokens,
                raw_media=args.raw_media)
    elif args.command == "check-frontends":
        check_frontends(args.pte, args.fixtures, args.audio)
    else:
        check(args.pte, args.fixtures, args.vision_soft_tokens, args.compare_pte, args.backend)
