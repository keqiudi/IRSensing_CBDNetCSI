"""Held-out test3 benchmark across ALL 7 SINR tiers (30/25/20/15/10/5/2 dB):
Preamble-CBDNet (3.80M, full 7-SINR) vs Raw noisy preamble CSI.
Logs MAE, RMSE, temporal TV, estimated sigma_mean, and batch=1 FP32 latency.
"""

import csv
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

MODEL_DIR = Path(__file__).resolve().parents[1]
SHARED = MODEL_DIR.parent / "00_common"
sys.path.insert(0, str(SHARED))
sys.path.insert(0, str(MODEL_DIR / "code"))

from cbdnet_v2 import CBDNetV2
from evaluate_stage1 import paired_error
from stage1_runtime import count_params, predict, start_cuda
from train_v2_improved import load_disk_roots, load_tier_split


def main():
    log_dir = MODEL_DIR / "results"
    log_dir.mkdir(parents=True, exist_ok=True)
    hw = start_cuda(20261205)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"[EVAL TEST3 ALL-7-SINR] GPU={hw['gpu']} (allow_tf32=True)", flush=True)

    ckpt_path = MODEL_DIR / "checkpoints/v2_all7sinr.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    meta = ckpt["metadata"]
    scale = float(meta["amplitude_scale"])
    cfg = meta["config"]
    ckpt_sha = sha256(ckpt_path.read_bytes()).hexdigest()[:12]
    best_ep = int(ckpt["best_epoch"])

    model = CBDNetV2(base_ch=cfg["base_ch"], est_ch=cfg["est_ch"]).cuda().eval()
    model.load_state_dict(ckpt["states"]["model"], strict=True)
    params = count_params(model)
    print(f"  Preamble-CBDNet: params={params:,} (best_ep={best_ep}, sha={ckpt_sha}, scale={scale:.6f})", flush=True)

    roots = load_disk_roots()
    mat_cache = {}
    tx10, ty10 = load_tier_split(10, "test", roots, mat_cache)

    tiers = [(30, ty10, ty10)]
    for s in (25, 20, 15, 10, 5, 2):
        if s == 10:
            tiers.append((10, tx10, ty10))
        else:
            txs, tys = load_tier_split(s, "test", roots, mat_cache)
            tiers.append((s, txs, tys))

    print(
        f"\n{'SINR':>5s} | {'N':>4s} | {'Raw MAE':>8s} | {'CBDNet MAE':>10s} | {'CBDNet RMSE':>11s} | "
        f"{'Drop vs Raw':>11s} | {'TV_den/cln':>13s} | {'ms/w':>6s}",
        flush=True,
    )
    print("-" * 92, flush=True)

    rows = []
    for s, tx, ty in tiers:
        raw_mae, raw_rmse = paired_error(tx, ty)
        tv_raw = float(np.mean(np.abs(np.diff(tx, axis=2))))
        tv_cln = float(np.mean(np.abs(np.diff(ty, axis=2))))

        pred, ms, _, _ = predict(model, tx, scale)
        neg_frac = float(np.mean(pred < 0))
        np.maximum(pred, 0.0, out=pred)
        mae, rmse = paired_error(pred, ty)
        tv_den = float(np.mean(np.abs(np.diff(pred, axis=2))))
        del pred
        torch.cuda.empty_cache()

        drop_raw = (1.0 - mae / raw_mae) * 100.0 if raw_mae > 1e-12 else 0.0
        print(
            f"{s:3d}dB | {len(tx):4d} | {raw_mae:8.5f} | {mae:10.5f} | {rmse:11.5f} | "
            f"{-drop_raw:+10.1f}% | {tv_den:.4f}/{tv_cln:.4f} | {ms:6.2f}",
            flush=True,
        )
        rows.append({
            "sinr_db": s,
            "n_test3_windows": len(tx),
            "raw_mae": f"{raw_mae:.6f}",
            "raw_rmse": f"{raw_rmse:.6f}",
            "cbdnet_mae": f"{mae:.6f}",
            "cbdnet_rmse": f"{rmse:.6f}",
            "mae_drop_vs_raw_pct": f"{drop_raw:.2f}",
            "tv_raw": f"{tv_raw:.6f}",
            "tv_clean30": f"{tv_cln:.6f}",
            "tv_cbdnet": f"{tv_den:.6f}",
            "neg_frac": f"{neg_frac:.6f}",
            "a4000_ms": f"{ms:.4f}",
            "best_epoch": best_ep,
            "ckpt_sha256": ckpt_sha,
        })

    csv_path = log_dir / "preamble_cbdnet_all7sinr_waveform.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[SAVED] {csv_path}", flush=True)


if __name__ == "__main__":
    main()
