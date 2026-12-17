#!/usr/bin/env python3
"""Build .loom_engram_token_map.bin for DeepSeek-V4.1-Flash exact 99,092 compressed Engram lookup.

Matches official deepseek-ai/DeepSeek-V4.1-Flash inference/engram.py build_compressed_token_map bit-for-bit!
"""
import argparse
import json
import os
import struct
import sys
from tokenizers import Regex, Tokenizer, normalizers


def build_map(model_dir: str) -> str:
    tok_path = os.path.join(model_dir, "tokenizer.json")
    out_path = os.path.join(model_dir, ".loom_engram_token_map.bin")
    if not os.path.isfile(tok_path):
        raise FileNotFoundError(f"Missing tokenizer.json in {model_dir}")

    backend = Tokenizer.from_file(tok_path)
    vocab_size = backend.get_vocab_size(with_added_tokens=True)
    cfg_path = os.path.join(model_dir, "config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        tc = cfg.get("text_config", cfg)
        vocab_size = max(vocab_size, int(tc.get("vocab_size", vocab_size)))

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    key_to_new = {}
    lookup = [0] * vocab_size
    for token_id in range(vocab_size):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text

        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id

    comp_vocab = len(key_to_new)
    with open(out_path, "wb") as f:
        f.write(b"DSV41TM\x00")
        f.write(struct.pack("<II", vocab_size, comp_vocab))
        f.write(struct.pack(f"<{vocab_size}i", *lookup))

    print(f"[build_dsv41_engram_map] Wrote {out_path} (vocab={vocab_size}, compressed={comp_vocab}, pad2->{lookup[2]})")
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", help="Path to DeepSeek-V4.1-Flash model directory")
    args = ap.parse_args()
    build_map(args.model_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
