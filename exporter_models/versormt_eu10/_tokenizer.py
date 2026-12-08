"""Build a HF ``tokenizer.json`` from versorMT-EU10's SentencePiece model.

``model/tokenizer.model`` is a Unigram SentencePiece model (nmt_nfkc
normalization, dummy prefix, extra whitespace removed, no byte fallback) whose
ids are the model's token ids. react-native-executorch loads HF
``tokenizer.json`` files, so this writes the same segmentation with only the
components its tokenizer implements: Precompiled normalizer, WhitespaceSplit +
Metaspace pre-tokenizer (SentencePiece's ``split_by_whitespace`` and
``remove_extra_whitespaces``), Unigram, Metaspace decoder.

There is no post-processor: the model takes the source ids alone, with no
``<s>`` or ``</s>``.
"""

import base64
import json


def build(spm_path: str) -> dict:
    from sentencepiece import sentencepiece_model_pb2 as pb

    proto = pb.ModelProto()
    with open(spm_path, "rb") as f:
        proto.ParseFromString(f.read())
    t, n = proto.trainer_spec, proto.normalizer_spec
    assert t.model_type == 1, "expected a Unigram model"
    assert not t.byte_fallback and t.split_by_whitespace and not t.treat_whitespace_as_suffix
    assert n.add_dummy_prefix and n.remove_extra_whitespaces and n.escape_whitespaces

    pieces = list(proto.pieces)
    # SentencePiece piece types: 2 = unknown, 3 = control (<s>, </s>).
    specials = [(i, p.piece) for i, p in enumerate(pieces) if p.type in (2, 3)]
    assert [i for i, _ in specials] == [t.unk_id, t.bos_id, t.eos_id], specials
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": i, "content": piece, "single_word": False, "lstrip": False,
             "rstrip": False, "normalized": False, "special": True}
            for i, piece in specials
        ],
        "normalizer": {
            "type": "Precompiled",
            "precompiled_charsmap": base64.b64encode(n.precompiled_charsmap).decode(),
        },
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "WhitespaceSplit"},
                {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True},
            ],
        },
        "post_processor": None,
        "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True},
        "model": {
            "type": "Unigram",
            "unk_id": t.unk_id,
            "byte_fallback": False,
            "vocab": [[p.piece, p.score] for p in pieces],
        },
    }


def write(spm_path: str, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(build(spm_path), f, ensure_ascii=False)
