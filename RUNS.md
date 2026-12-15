# Run log

One row per training run. `tokens` = `steps x batch x grad_accum x ctx`.
`hours` = GPU wall-clock hours on Kaggle. `best val` = best validation loss at the last
checkpoint. Checkpoints live in `/kaggle/working/<out>/<run_name>/ckpt_last.pt` and keep the
weights, the AdamW state, the amp scaler, the step and the lr schedule, so a run continues in
a new session with the same command and a higher `--steps`.

| run | params | tokens | hours | best val | checkpoint | status |
|---|---|---|---|---|---|---|
| ts_30m | 27.53M | 1.83B | ~10 |  | runs/ts_30m/ckpt_last.pt | running (Kaggle "Cinder REAL" version #2, 14,000 steps) |
| ts_120m | 117.20M | 2.49B |  |  | runs/ts_120m/ckpt_last.pt | not started (19,000 steps, about 14 h) |
| ts_120m_clean | 117.20M | 2.49B |  |  | runs/ts_120m_clean/ckpt_last.pt | not started (19,000 steps, about 14 h) |

## Notes

- `ts_30m`: `configs/tinystories_30m.yaml`, 8 layers, 512 wide, 8 heads, ctx 1024,
  batch 16 x grad_accum 8. Data: `dajinbuu/cinder-tiny`.
- `ts_120m`: `configs/ts_120m.yaml`, 16 layers, 768 wide, 12 heads, ctx 1024,
  batch 8 x grad_accum 16 (same 131,072 tokens per step). Data: `dajinbuu/cinder-tiny`.
- `ts_120m_clean`: `configs/ts_120m_clean.yaml`, same model and schedule, reads
  `/kaggle/input/cinder-tiny-clean/{train.bin,val.bin}` (dataset `dajinbuu/cinder-tiny-clean`).
  Build that dataset with the same tokenizer and vocab 4096 (uint16), so the two runs differ
  only in the data. The cleaning step is not written yet.
- Loss printed and logged is per-token cross entropy, averaged over the `grad_accum` batches.
