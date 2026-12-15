"""Training loop: fp16 AMP, AdamW, warmup+cosine, grad accumulation, resumable.

    python -m cinder.train --config configs/smoke.yaml
    torchrun --nproc_per_node=2 -m cinder.train --config configs/tinystories_30m.yaml

Every ckpt_every steps it writes out/<run_name>/ckpt_last.pt (weights + AdamW
state + step + best val loss) and appends metrics to metrics.csv. On start it
resumes from ckpt_last.pt if present, so a 12 h Kaggle session that dies at
hour 11 loses at most the last interval.

Given an optional --resume (or an existing ckpt_last.pt) the loop continues
from the saved step. Pass --steps N to cap a run (e.g. the smoke test).
"""

import argparse
import math
import os
import time

import torch
import yaml

from cinder.data import BinDataset
from cinder.model import build_gpt


def load_cfg(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def lr_at(step: int, t: dict) -> float:
    if step < t["warmup"]:
        return t["lr"] * (step + 1) / t["warmup"]
    prog = (step - t["warmup"]) / max(1, t["max_steps"] - t["warmup"])
    prog = min(1.0, prog)
    return t["min_lr"] + 0.5 * (t["lr"] - t["min_lr"]) * (1 + math.cos(math.pi * prog))


@torch.no_grad()
def evaluate(model, ds, ctx, batch, iters, device):
    model.eval()
    xs = [ds.get_batch(batch, ctx, device) for _ in range(iters)]
    loss = sum(model(x, y)[1].item() for x, y in xs) / len(xs)
    model.train()
    return loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=None, help="override train.max_steps")
    ap.add_argument("--data", default=None, help="override data path (local testing)")
    ap.add_argument("--val", default=None, help="override val path (local testing)")
    ap.add_argument("--out", default=None, help="override output dir (local testing)")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    mc, tc = cfg["model"], cfg["train"]
    if args.steps:
        tc["max_steps"] = args.steps
    if args.data:
        cfg["data"] = args.data
    if args.val:
        cfg["val"] = args.val
    if args.out:
        cfg["out"] = args.out

    ddp = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if ddp:
        import torch.distributed as dist
        dist.init_process_group("nccl")
        rank, local_rank = dist.get_rank(), int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        rank, device = 0, "cuda" if torch.cuda.is_available() else "cpu"
    is_main = rank == 0

    torch.manual_seed(1337 + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_ds = BinDataset(cfg["data"])
    val_ds = BinDataset(cfg["val"])
    model = build_gpt(mc).to(device)
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    raw = model.module if ddp else model
    n_params = raw.num_params()
    if is_main:
        print(f"run={cfg['run_name']} params={n_params / 1e6:.2f}M  train_tokens={len(train_ds):,}")

    decay = [p for p in raw.parameters() if p.dim() >= 2]
    nodecay = [p for p in raw.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": tc.get("weight_decay", 0.1)},
         {"params": nodecay, "weight_decay": 0.0}],
        lr=tc["lr"], betas=(0.9, 0.95), fused=(device != "cpu"),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device != "cpu")

    out = os.path.join(cfg["out"], cfg["run_name"])
    os.makedirs(out, exist_ok=True)
    ckpt_path = os.path.join(out, "ckpt_last.pt")
    start_step, best_val = 0, float("inf")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        raw.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step, best_val = ck["step"], ck.get("best_val", float("inf"))
        # restore the lr schedule and the amp scaler, not just weights, so a run
        # split over several sessions follows the same curve
        sched = ck.get("sched")
        if sched:
            for k in ("lr", "min_lr", "warmup"):
                tc[k] = sched[k]
            if sched["max_steps"] != tc["max_steps"] and is_main:
                print(f"note: max_steps {sched['max_steps']} -> {tc['max_steps']}, "
                      "the cosine tail is restretched from the new total")
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        if is_main:
            print(f"resumed from step {start_step} (best val {best_val:.4f}, "
                  f"next lr {lr_at(start_step, tc):.2e})")
        if start_step >= tc["max_steps"]:
            if is_main:
                print("checkpoint already reached max_steps; raise train.max_steps to continue")
            return

    def save(step, best):
        if not is_main:
            return
        tmp = ckpt_path + ".tmp"
        torch.save({"model": raw.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "sched": {k: tc[k] for k in ("lr", "min_lr", "warmup", "max_steps")},
                    "step": step, "best_val": best, "cfg": cfg}, tmp)
        os.replace(tmp, ckpt_path)

    def log(step, loss, lr, tokens_per_s, val=None):
        if not is_main:
            return
        path = os.path.join(out, "metrics.csv")
        new = not os.path.exists(path)
        with open(path, "a") as f:
            if new:
                f.write("step,loss,lr,tokens_per_s,val_loss\n")
            f.write(f"{step},{loss:.4f},{lr:.2e},{tokens_per_s:.0f},{'' if val is None else f'{val:.4f}'}\n")

    ga = tc.get("grad_accum", 1)
    acc_mult = int(os.environ.get("WORLD_SIZE", 1))
    ckpt_every = cfg.get("ckpt_every", 1000)
    eval_every = cfg.get("eval_every", 500)
    model.train()
    t0 = time.time()
    run_loss = 0.0
    last_log = start_step
    for step in range(start_step, tc["max_steps"]):
        lr = lr_at(step, tc)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(ga):
            x, y = train_ds.get_batch(tc["batch"], mc["ctx"], device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device != "cpu"):
                _, loss = model(x, y)
            run_loss += loss.detach()
            scaler.scale(loss / ga).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw.parameters(), tc.get("grad_clip", 1.0))
        scaler.step(opt)
        scaler.update()

        if (step + 1) % tc.get("log_every", 10) == 0:
            secs = time.time() - t0
            # run_loss holds one loss per micro-batch, ga of them per step
            avg_loss = run_loss.item() / ((step + 1 - last_log) * ga)
            tps = (step + 1 - last_log) * tc["batch"] * ga * acc_mult * mc["ctx"] / max(secs, 1e-6)
            if is_main:
                print(f"step {step + 1:6d} loss {avg_loss:.4f} lr {lr:.2e} {tps / 1000:.1f}k tok/s")
            log(step + 1, avg_loss, lr, tps)
            run_loss, t0, last_log = 0.0, time.time(), step + 1

        if (step + 1) % eval_every == 0:
            val = evaluate(raw, val_ds, mc["ctx"], tc["batch"], cfg.get("eval_iters", 50), device)
            if is_main:
                print(f"  val {val:.4f}")
            if val < best_val:
                best_val = val

        if (step + 1) % ckpt_every == 0:
            save(step + 1, best_val)
            if is_main:
                print(f"  saved ckpt @ {step + 1}")

    save(tc["max_steps"], best_val)
    if is_main:
        print(f"done. best val loss {best_val:.4f}  ckpt: {ckpt_path}")
    if ddp:
        import torch.distributed as dist
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
