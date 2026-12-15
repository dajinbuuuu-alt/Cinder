"""Evaluate a checkpoint and generate text.

    python -m cinder.sample --run runs/smoke --prompt "Once upon a time" --tokens 200
"""

import argparse
import math
import os

import torch

from cinder.data import BinDataset
from cinder.model import build_gpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir, e.g. runs/smoke")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--ckpt", default="ckpt_last.pt")
    ap.add_argument("--eval-val", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(os.path.join(args.run, args.ckpt), map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = build_gpt(cfg["model"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"step {ck['step']}  params {model.num_params() / 1e6:.2f}M  best val {ck.get('best_val', float('nan')):.4f}")

    if args.eval_val:
        ds = BinDataset(cfg["val"])
        with torch.no_grad():
            losses = [model(*ds.get_batch(cfg["train"]["batch"], cfg["model"]["ctx"], device))[1].item() for _ in range(50)]
        v = sum(losses) / len(losses)
        print(f"val loss {v:.4f}  perplexity {math.exp(v):.2f}")

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(os.path.dirname(cfg["data"]), "tokenizer.json"))
    ids = tok.encode(args.prompt, add_special_tokens=False).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        y = model.generate(x, args.tokens, args.temperature, args.top_k)[0].tolist()
    print("-" * 60)
    print(tok.decode(y))
    print("-" * 60)


if __name__ == "__main__":
    main()
