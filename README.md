# Cinder v1

A small GPT (transformer decoder) trained from scratch, sized for Kaggle's free GPU (T4 x2, ~30 h/week).

```
cinder/model.py    GPT: tok+pos emb, causal SDPA attention, SwiGLU, RMSNorm, tied head
cinder/data.py     BPE tokenizer training + tokenization to uint16 train.bin / val.bin
cinder/train.py    fp16 AMP, AdamW, warmup+cosine, grad accum, DDP, resumable checkpoints
cinder/sample.py   val loss/perplexity + text generation from a checkpoint
configs/           smoke.yaml (50 steps), tinystories_30m.yaml (real run)
tools/get_data.py  TinyStories / Shakespeare download
notebooks/         kaggle_train.ipynb
assistant.md       the browser-assistant plan and how it relates to this model
pkg/               ready-to-upload code dataset (zip + metadata)
```

## Done on this machine (2026-12-02)

- Python 3.12 + `.venv` (CPU torch 2.15, tokenizers, pyyaml, kaggle).
- TinyStories downloaded to `data/raw/` (2.25 GB).
- Tokenized into `data/cinder/`: `tokenizer.json`, `train.bin`, `val.bin` — **565M tokens**, vocab 4096,
  uint16, with `dataset-metadata.json` for the `cinder-tiny` dataset.
- Verified end to end: training, checkpointing, resume, eval, sampling. 40-step smoke on the real data went
  8.18 → 6.80 loss; resuming from a checkpoint works; sampling produces story-shaped text.

## Remaining: upload and train on Kaggle (needs your API key)

1. Save your Kaggle credentials to `C:\Users\dajin\.kaggle\access_token` (Kaggle → Settings → API → a
   `KGAT_` token, stored as the raw token with no `KEY=` prefix). The legacy `kaggle.json` still works, but
   a `KGAT_` token must not go in `kaggle.json`: the API rejects it as a Basic-auth key.
2. Dataset ids are already set to `dajinbuu/cinder-tiny` and `dajinbuu/cinder-code`.
3. The corpus is uploaded: `dajinbuu/cinder-tiny` (public). To push new data, re-run the tokenizer, set
   `"isPrivate": false` in `data/cinder/dataset-metadata.json`, then (from Git Bash; pass an absolute path,
   the CLI mis-handles relative ones on Windows):
   ```bash
   ./.venv/Scripts/kaggle.exe datasets version -p "$(cygpath -w "$(pwd)/data/cinder")" --dir-mode zip -m "update"
   ```
4. The code is uploaded: `dajinbuu/cinder-code` (public, unzipped files). `datasets version` and
   `metadata --update` both need a full settings block in `dataset-metadata.json` (`title`, `subtitle`,
   `description`, `licenses`) plus `"isPrivate": false`; settings-only changes need no re-upload:
   `kaggle datasets metadata dajinbuu/cinder-code -p "$(cygpath -w "$(pwd)/pkg")" --update`.
5. New Kaggle notebook → accelerator **GPU T4 x2**, internet **off**, attach both datasets, paste
   `notebooks/kaggle_train.ipynb`. The setup cell finds the data and unzips the code. Run the smoke cell,
   then the real cell with **Save & Run All**.

If `datasets create` refuses because the id already exists, use `datasets version -p <dir> -m "initial"`.

## Sizing

`tokens_per_step = batch × grad_accum × ctx`. `ts_30m` does 16 × 8 × 1024 = 131k tokens/step, so 60k steps
≈ 7.9B tokens (14 epochs over the 562M-token train split). Watch printed `tok/s`; at ~50k tok/s that is ~44 h,
i.e. 1.5 weeks of quota across resumed sessions. For a first complete model in one week, set
`max_steps: 25000` (~3.3B tokens, ~6 epochs).
