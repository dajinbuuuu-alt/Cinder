"""Data: train a BPE tokenizer, tokenize text to uint16 shards, sample batches.

Run locally before you ever spend GPU time:

    python tools/get_data.py tinystories
    python -m cinder.data prep --text data/raw/TinyStoriesV2-GPT4-*.txt --out data/cinder --vocab 4096

It writes tokenizer.json, train.bin and val.bin. Upload data/cinder/ as a
private Kaggle Dataset named e.g. "cinder-tiny" and attach it to the notebook;
it appears at /kaggle/input/cinder-tiny/.
"""

import argparse
import glob
import os
import time

import numpy as np


def train_tokenizer(texts, vocab_size: int, out_path: str):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train(texts, trainer)
    tok.save(out_path)
    return tok


def tokenize(tok, text: str, batch_docs: int = 2000, label: str = "") -> np.ndarray:
    """Encode a whole document stream to uint16 in bounded-memory batches."""
    eot = tok.token_to_id("<|endoftext|>")
    docs = text.split("<|endoftext|>")
    out = np.empty(len(text) + len(docs), dtype=np.uint16)  # strict upper bound
    pos = 0
    t0 = time.time()
    for i in range(0, len(docs), batch_docs):
        for enc in tok.encode_batch(docs[i:i + batch_docs], add_special_tokens=False):
            n = len(enc.ids)
            out[pos:pos + n] = enc.ids
            pos += n
            out[pos] = eot
            pos += 1
        if label and i % (batch_docs * 50) == 0 and i > 0:
            print(f"  {label}: {i:,}/{len(docs):,} docs, {pos / 1e6:.1f}M tokens, "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
    return out[:pos]


def cmd_prep(args):
    from tokenizers import Tokenizer

    os.makedirs(args.out, exist_ok=True)
    files = sorted(f for pattern in args.text for f in glob.glob(pattern)
                   if not f.endswith((".bin", ".npy")))
    assert files, f"no text files matched {args.text}"
    tok_path = os.path.join(args.out, "tokenizer.json")
    if os.path.exists(tok_path) and not args.retrain:
        tok = Tokenizer.from_file(tok_path)
        print("reusing existing tokenizer", flush=True)
    else:
        tok = train_tokenizer(files, args.vocab, tok_path)
        print(f"trained tokenizer, vocab={tok.get_vocab_size()}", flush=True)
    assert tok.get_vocab_size() < 65536, "vocab must fit in uint16"

    # Tokenize each file to a .part shard, then split for val *after* everything is on disk.
    paths = []
    total = 0
    for f in files:
        print(f"tokenizing {os.path.basename(f)} ...", flush=True)
        with open(f, encoding="utf-8", errors="ignore") as fh:
            ids = tokenize(tok, fh.read(), label=os.path.basename(f))
        part = os.path.join(args.out, os.path.basename(f) + ".part.bin")
        ids.tofile(part)
        paths.append(part)
        total += len(ids)
        del ids

    # Concatenate shards into train.bin/val.bin without loading them at once.
    val_n = max(1, int(total * args.val_frac))
    boundary = total - val_n
    written = 0
    with open(os.path.join(args.out, "train.bin"), "wb") as tr, \
         open(os.path.join(args.out, "val.bin"), "wb") as va:
        for p in paths:
            a = np.fromfile(p, dtype=np.uint16)
            cut = min(len(a), max(0, boundary - written))
            tr.write(a[:cut].tobytes())
            if cut < len(a):
                va.write(a[cut:].tobytes())
            written += len(a)
            os.remove(p)
    print(f"tokens: {total:,}  train: {boundary:,}  val: {val_n:,}  dtype=uint16", flush=True)


class BinDataset:
    """Token stream held in RAM; get_batch returns (x, y) shifted by one."""

    def __init__(self, path: str):
        # Load the whole file once. Kaggle's input mount is slow on random reads
        # (memmap cost ~4 s per batch there); train.bin is ~1.1 GB and fits in RAM.
        self.data = np.fromfile(path, dtype=np.uint16)

    def __len__(self):
        return len(self.data)

    def get_batch(self, batch: int, ctx: int, device: str = "cuda"):
        import torch

        ix = np.random.randint(0, len(self.data) - ctx - 1, size=batch)
        x = np.stack([self.data[i:i + ctx] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1:i + 1 + ctx] for i in ix]).astype(np.int64)
        return (torch.from_numpy(x).to(device, non_blocking=True),
                torch.from_numpy(y).to(device, non_blocking=True))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--text", nargs="+", required=True, help="glob(s) of raw .txt files")
    p.add_argument("--out", required=True)
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--val-frac", type=float, default=0.005)
    p.add_argument("--retrain", action="store_true")
    p.set_defaults(func=cmd_prep)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
