"""Train Preamble-CBDNet jointly across ALL 7 SINR tiers (2-30 dB).

- Uses exact aligned manifests for 25/20/15/10/5/2 dB + 30 dB clean identity pairs
  with strict cross-volunteer isolation (test3 100% held out for final blind evaluation).
- Architecture & training:
  1) CBDNetV2 (TFNoiseEstimator + multi-scale SigmaFiLM + Soft Noise-Gated Skip + TFResBlock-ECA + Bilinear UpFuse)
  2) Scale-balanced Charbonnier + temporal/frequency gradient + dual-supervised asymmetric local-RMS loss
  3) Continuous synthetic noise scaling gamma ~ U[0, 1.25] + 30 dB identity supervision
  4) BF16 mixed precision + AdamW + CosineAnnealingLR + gradient clipping (1.0)
"""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.io import loadmat
import torch
from torch.nn import functional as F

from cbdnet_v2 import CBDNetV2, cbdnet_v2_loss, local_rms_map

MODEL_DIR = Path(__file__).resolve().parents[1]
PROJECT = MODEL_DIR.parents[1]
SHARED = MODEL_DIR.parent / "00_common"
sys.path.insert(0, str(SHARED))

from evaluate_stage1 import paired_error
from stage1_paper import atomic_checkpoint, atomic_json, resume_state, save_resume
from stage1_runtime import count_params, predict, start_cuda


def load_disk_roots() -> dict[str, Path]:
    cfg = json.loads((SHARED / "disk_paths.json").read_text(encoding="utf-8-sig"))
    return {k: Path(v["root"]) for k, v in cfg.items() if isinstance(v, dict) and "root" in v}


def manifest_path_for(sinr_db: int) -> Path:
    return SHARED / ("windows_manifest.csv" if sinr_db == 10 else f"windows_manifest_{sinr_db}db.csv")


def load_tier_split(sinr_db: int, split: str, roots: dict[str, Path], mat_cache: dict):
    mpath = manifest_path_for(sinr_db)
    rows = []
    with mpath.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] != split or r["stage1_pair_usable"] != "1":
                continue
            assert (r["volunteer"] == "test3") == (split == "test"), f"Leakage detected: {r}"
            assert r["window_source"] == "actionArea"
            if sinr_db == 10:
                sn, en = int(r["reference_start_packet_10db"]), int(r["reference_end_packet_10db"])
                mn = r["mat_10db"]
            else:
                sn, en = int(r["reference_start_packet_noisy"]), int(r["reference_end_packet_noisy"])
                mn = r["mat_noisy"]
            sc, ec = int(r["paired_start_packet_30db"]), int(r["paired_end_packet_30db"])
            rows.append((r["disk"], mn, r["mat_30db"], sn, en, sc, ec))

    noisy = np.empty((len(rows), 52, 500), dtype=np.float32)
    clean = np.empty((len(rows), 52, 500), dtype=np.float32)
    for i, (disk, mn, mc, sn, en, sc, ec) in enumerate(rows):
        pn = roots[disk] / mn
        pc = roots[disk] / mc
        if pn not in mat_cache:
            mat = loadmat(pn)
            k = [key for key in mat if not key.startswith("__")][0]
            mat_cache[pn] = np.asarray(np.abs(mat[k]), dtype=np.float32)
        if pc not in mat_cache:
            mat = loadmat(pc)
            k = [key for key in mat if not key.startswith("__")][0]
            mat_cache[pc] = np.asarray(np.abs(mat[k]), dtype=np.float32)
        noisy[i] = mat_cache[pn][:, sn - 1:en]
        clean[i] = mat_cache[pc][:, sc - 1:ec]
    assert np.isfinite(noisy).all() and (noisy >= 0).all() and np.isfinite(clean).all() and (clean >= 0).all()
    return noisy, clean


@torch.no_grad()
def evaluate_tier(model, x_np: np.ndarray, y_np: np.ndarray, scale: float, batch_size: int = 32, use_bf16: bool = True):
    model.eval()
    preds = np.empty_like(x_np, dtype=np.float32)
    sig_sum = 0.0
    n = len(x_np)
    for i in range(0, n, batch_size):
        xb = torch.from_numpy((x_np[i:i + batch_size] / scale)[:, None]).cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            est, sig = model(xb, return_noise=True)
        preds[i:i + batch_size] = est.float().squeeze(1).cpu().numpy() * scale
        sig_sum += float(sig.float().mean()) * len(xb)
    neg_frac = float(np.mean(preds < 0))
    np.maximum(preds, 0.0, out=preds)
    mae, rmse = paired_error(preds, y_np)
    tv = float(np.mean(np.abs(np.diff(preds, axis=2))))
    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "tv_time": tv,
        "sigma_mean": sig_sum / n,
        "neg_frac": neg_frac,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=MODEL_DIR / "configs/v2_all7sinr.json")
    parser.add_argument("--smoke-only", action="store_true", help="Run 2-epoch speed/VRAM/latency gate only")
    args = parser.parse_args()

    log_dir = args.log_dir.resolve()
    assert log_dir.is_relative_to(MODEL_DIR / "logs") and log_dir != MODEL_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    sinrs = list(cfg["sinrs"])  # [25, 20, 15, 10, 5, 2]
    use_bf16 = bool(cfg.get("use_bf16", True))
    rms_shape = tuple(cfg["rms_shape"])

    hardware = start_cuda(cfg["seed"])
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"[A1 v2_improved] Hardware: {hardware['gpu']}, torch={hardware['torch']}, bf16={use_bf16}", flush=True)

    roots = load_disk_roots()
    mat_cache = {}
    t_load = perf_counter()

    train_x_parts, train_y_parts = [], []
    val_by_sinr = {}
    for s in sinrs:
        tx, ty = load_tier_split(s, "train", roots, mat_cache)
        vx, vy = load_tier_split(s, "val", roots, mat_cache)
        train_x_parts.append(tx)
        train_y_parts.append(ty)
        val_by_sinr[s] = (vx, vy)
        print(f"  Loaded {s:2d} dB: train={len(tx)}, val={len(vx)}", flush=True)

    # Clean 30 dB identity pairs (derived from 10 dB manifest clean30 pool, zero test3 leakage)
    clean30_tr = train_y_parts[sinrs.index(10)].copy()
    clean30_val = val_by_sinr[10][1].copy()
    if cfg.get("include_clean30_identity", True):
        train_x_parts.append(clean30_tr)
        train_y_parts.append(clean30_tr)
        val_by_sinr[30] = (clean30_val, clean30_val)
        print(f"  Added  30 dB identity: train={len(clean30_tr)}, val={len(clean30_val)}", flush=True)

    x_all = np.concatenate(train_x_parts, axis=0)
    y_all = np.concatenate(train_y_parts, axis=0)
    scale = float(np.quantile(np.concatenate((x_all, y_all)), 0.999))
    assert np.isfinite(scale) and scale > 0
    print(
        f"  Loaded {len(x_all)} total real train windows across 2-30 dB in {perf_counter()-t_load:.1f}s | scale(q99.9)={scale:.9g}",
        flush=True,
    )

    # Build normalized tensors on CPU (pinned/fast slice) + precompute real-pair target_sigma
    x_norm = torch.from_numpy((x_all / scale)[:, None])
    y_norm = torch.from_numpy((y_all / scale)[:, None])
    with torch.no_grad():
        sig_parts = []
        for i in range(0, len(x_norm), 128):
            res_b = (x_norm[i:i + 128] - y_norm[i:i + 128]).cuda()
            # Zero exact target for clean 30 dB identity pairs (residual == 0)
            is_zero = (res_b.abs().amax(dim=(1, 2, 3)) < 1e-12)
            s_b = local_rms_map(res_b, rms_shape)
            s_b[is_zero] = 0.0
            sig_parts.append(s_b.cpu())
        real_target_sigma = torch.cat(sig_parts, dim=0)

    # Build tier-centered residual donor pool from the 6 noisy SINRs for continuous synthetic scaling
    res_donor_parts = []
    for s_idx, s in enumerate(sinrs):
        r = (train_x_parts[s_idx] - train_y_parts[s_idx]) / scale
        r = r - r.mean(axis=(0, 2), keepdims=True)
        res_donor_parts.append(r)
    res_pool = torch.from_numpy(np.concatenate(res_donor_parts, axis=0)[:, None])
    clean_pool = torch.from_numpy((clean30_tr / scale)[:, None])
    print(f"  Residual donor pool: {len(res_pool)} windows | Clean pool: {len(clean_pool)} windows", flush=True)

    model = CBDNetV2(base_ch=cfg["base_ch"], est_ch=cfg["est_ch"]).cuda()
    n_params = count_params(model)
    print(f"  CBDNetV2 params: {n_params:,} (vs v1_paper 6,788,866 -> {100.0*n_params/6788866:.1f}%)", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )
    n_epochs = 2 if args.smoke_only else int(cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(cfg["epochs"]), eta_min=cfg["min_lr"]
    )

    manifest_hashes = {f"{s}db": sha256(manifest_path_for(s).read_bytes()).hexdigest() for s in sinrs}
    metadata = {
        "version": cfg["version"],
        "model_id": "A1_v2_improved",
        "source_tag": "参考原论文自研改进",
        "sinrs": sinrs,
        "include_clean30_identity": bool(cfg.get("include_clean30_identity", True)),
        "amplitude_scale": scale,
        "params_count": n_params,
        "split_sha256": sha256((SHARED / "split.csv").read_bytes()).hexdigest(),
        "manifest_hashes": manifest_hashes,
        "config": cfg,
    }

    best_path = MODEL_DIR / ("checkpoints/v2_debug_smoke.pt" if args.smoke_only else "checkpoints/v2_all7sinr.pt")
    last_path = MODEL_DIR / ("checkpoints/v2_debug_smoke_last.pt" if args.smoke_only else "checkpoints/v2_all7sinr_last.pt")
    run_json = log_dir / ("a1_v2_smoke.json" if args.smoke_only else "a1_v2_improved_run.json")

    start_epoch = 1
    best_score = float("inf")
    best_epoch = 0
    history = []
    total_updates = 0

    if not args.smoke_only and last_path.exists():
        progress = resume_state(last_path, metadata, {"model": model}, {"optimizer": optimizer, "scheduler": scheduler})
        start_epoch = int(progress.get("epoch", 0)) + 1
        best_score = float(progress.get("best_score", float("inf")))
        best_epoch = int(progress.get("best_epoch", 0))
        history = list(progress.get("history", []))
        total_updates = int(progress.get("total_updates", 0))
        print(f"  Resuming from epoch {start_epoch} (best_epoch={best_epoch}, best_score={best_score:.6f})", flush=True)

    batch_size = int(cfg["batch"])
    syn_count = int(round(len(x_norm) * float(cfg["syn_ratio_per_epoch"])))
    syn_lo, syn_hi = float(cfg["syn_scale_range"][0]), float(cfg["syn_scale_range"][1])
    syn_zero_p = float(cfg["syn_zero_prob"])

    torch.cuda.reset_peak_memory_stats()
    t_train = perf_counter()

    for epoch in range(start_epoch, n_epochs + 1):
        te = perf_counter()
        lr_cur = optimizer.param_groups[0]["lr"]
        model.train()

        # Real paired batches
        real_perm = torch.randperm(len(x_norm))
        real_batches = real_perm.split(batch_size)

        # Continuously scaled synthetic batches
        syn_c_idx = torch.randint(len(clean_pool), (syn_count,))
        syn_r_idx = torch.randint(len(res_pool), (syn_count,))
        syn_batches = list(zip(syn_c_idx.split(batch_size), syn_r_idx.split(batch_size)))

        # Interleave real and synthetic batches smoothly
        steps = [("real", rb) for rb in real_batches] + [("syn", sb) for sb in syn_batches]
        order = torch.randperm(len(steps)).tolist()

        loss_sum = rec_sum = grad_sum = est_sum = 0.0
        n_seen = 0

        for idx in order:
            kind, b = steps[idx]
            if kind == "real":
                noisy = x_norm[b].cuda(non_blocking=True)
                clean = y_norm[b].cuda(non_blocking=True)
                tsig = real_target_sigma[b].cuda(non_blocking=True)
            else:
                cb, rb = b
                clean = clean_pool[cb].cuda(non_blocking=True)
                res = res_pool[rb].cuda(non_blocking=True)
                # Random continuous scaling gamma ~ U[syn_lo, syn_hi], with syn_zero_p chance of exact 0
                B = len(clean)
                gamma = torch.empty((B, 1, 1, 1), device="cuda").uniform_(syn_lo, syn_hi)
                zero_mask = torch.rand((B, 1, 1, 1), device="cuda") < syn_zero_p
                gamma = torch.where(zero_mask, torch.zeros_like(gamma), gamma)
                noisy = (clean + gamma * res).clamp_min(0.0)
                eff_res = noisy - clean
                tsig = local_rms_map(eff_res, rms_shape)
                tsig[zero_mask.squeeze(1).squeeze(1).squeeze(1)] = 0.0

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                est, sig = model(noisy, return_noise=True)
                loss, parts = cbdnet_v2_loss(
                    est, clean, sig, tsig,
                    w_grad_t=cfg["w_grad_t"],
                    w_grad_f=cfg["w_grad_f"],
                    w_est=cfg["w_est"],
                    w_tv=cfg["w_tv"],
                )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}: {loss}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            optimizer.step()

            bs = len(clean)
            loss_sum += float(loss.detach()) * bs
            rec_sum += parts["rec"] * bs
            grad_sum += parts["grad"] * bs
            est_sum += parts["est"] * bs
            n_seen += bs
            total_updates += 1

        scheduler.step()

        # Validation across all 7 tiers (30/25/20/15/10/5/2 dB)
        val_metrics = {}
        for s in [30] + sinrs:
            if s in val_by_sinr:
                val_metrics[str(s)] = evaluate_tier(model, val_by_sinr[s][0], val_by_sinr[s][1], scale, batch_size=32, use_bf16=use_bf16)

        noisy_maes = [val_metrics[str(s)]["mae"] for s in sinrs]
        geo_mae6 = float(math.exp(sum(math.log(max(m, 1e-12)) for m in noisy_maes) / len(noisy_maes)))
        macro_mae6 = float(np.mean(noisy_maes))
        id30_mae = float(val_metrics["30"]["mae"]) if "30" in val_metrics else 0.0
        # Composite selection score: geometric mean across 2-25 dB + 0.5 * 30 dB identity MAE
        score = geo_mae6 + 0.5 * id30_mae
        sec = perf_counter() - te

        rec_row = {
            "epoch": epoch,
            "lr": lr_cur,
            "train_loss": loss_sum / n_seen,
            "train_rec": rec_sum / n_seen,
            "train_grad": grad_sum / n_seen,
            "train_est": est_sum / n_seen,
            "val_geo_mae6": geo_mae6,
            "val_macro_mae6": macro_mae6,
            "val_30db_id_mae": id30_mae,
            "val_score": score,
            "val_by_sinr": val_metrics,
            "seconds": sec,
        }
        history.append(rec_row)

        is_best = score < best_score
        if is_best:
            best_score = score
            best_epoch = epoch
            atomic_checkpoint(best_path, {
                "metadata": metadata,
                "states": {"model": model.state_dict()},
                "best_epoch": best_epoch,
                "best_score": best_score,
                "val_by_sinr": val_metrics,
            })

        if not args.smoke_only:
            save_resume(last_path, metadata, {"model": model}, {"optimizer": optimizer, "scheduler": scheduler}, {
                "epoch": epoch,
                "best_epoch": best_epoch,
                "best_score": best_score,
                "total_updates": total_updates,
                "history": history,
            })

        atomic_json(run_json, {
            "hardware": hardware,
            "metadata": metadata,
            "params_count": n_params,
            "peak_vram_mib": torch.cuda.max_memory_allocated() / (1024 * 1024),
            "best_epoch": best_epoch,
            "best_score": best_score,
            "total_updates": total_updates,
            "history": history,
        })

        print(
            f"[Ep {epoch:02d}/{n_epochs}] lr={lr_cur:.2e} | "
            f"val_MAE(30/25/20/15/10/5/2)="
            f"{val_metrics['30']['mae']:.4f}/{val_metrics['25']['mae']:.4f}/{val_metrics['20']['mae']:.4f}/"
            f"{val_metrics['15']['mae']:.4f}/{val_metrics['10']['mae']:.4f}/{val_metrics['5']['mae']:.4f}/{val_metrics['2']['mae']:.4f} "
            f"| geo6={geo_mae6:.5f} {'*BEST*' if is_best else ''} ({sec:.1f}s)",
            flush=True,
        )

    peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    avg_ep_s = float(np.mean([h["seconds"] for h in history[-min(len(history), 5):]]))
    print(
        f"[TRAIN DONE] wall={perf_counter()-t_train:.1f}s | avg_ep={avg_ep_s:.1f}s | "
        f"peak_VRAM={peak_mib:.0f} MiB | best_ep={best_epoch} | best_score={best_score:.5f}",
        flush=True,
    )

    if args.smoke_only:
        # Exact RTX A4000 batch=1 FP32 latency benchmark (same protocol as v1_paper: 200 windows)
        model.eval()
        dummy_x = val_by_sinr[10][0][:200]
        _, ms_win, _, _ = predict(model, dummy_x, scale)
        est_60ep_min = avg_ep_s * int(cfg["epochs"]) / 60.0
        print(
            f"[SMOKE BENCHMARK] params={n_params:,} | A4000 batch=1 FP32={ms_win:.3f} ms/win | "
            f"peak_VRAM={peak_mib:.0f} MiB | 60-epoch ETA={est_60ep_min:.1f} min",
            flush=True,
        )
        return

    # Full held-out test3 evaluation across ALL 7 tiers (30/25/20/15/10/5/2 dB): Preamble-CBDNet vs Raw
    print("\n=== HELD-OUT TEST3 FULL 7-SINR WAVEFORM BENCHMARK (Preamble-CBDNet vs Raw) ===", flush=True)
    best_saved = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_saved["states"]["model"], strict=True)
    model.eval()
    v2_sha = sha256(best_path.read_bytes()).hexdigest()[:12]

    wave_rows = []
    # Load test3 10 dB first so we also have exact clean30 test3 (634 wins) for 30 dB identity test
    tx10, ty10 = load_tier_split(10, "test", roots, mat_cache)
    test_tiers = [(30, ty10, ty10)]
    for s in sinrs:
        if s == 10:
            test_tiers.append((10, tx10, ty10))
        else:
            txs, tys = load_tier_split(s, "test", roots, mat_cache)
            test_tiers.append((s, txs, tys))

    print(
        f"{'SINR':>5s} | {'N':>4s} | {'Raw MAE':>8s} | {'CBDNet MAE':>10s} | "
        f"{'Drop vs Raw':>11s} | {'TV_den/cln':>11s} | {'ms/w':>6s}",
        flush=True,
    )
    print("-" * 76, flush=True)

    for s, tx, ty in test_tiers:
        raw_mae, raw_rmse = paired_error(tx, ty)
        tv_raw = float(np.mean(np.abs(np.diff(tx, axis=2))))
        tv_cln = float(np.mean(np.abs(np.diff(ty, axis=2))))

        p_v2, ms_v2, _, _ = predict(model, tx, scale)
        neg_v2 = float(np.mean(p_v2 < 0))
        np.maximum(p_v2, 0.0, out=p_v2)
        mae_v2, rmse_v2 = paired_error(p_v2, ty)
        tv_v2 = float(np.mean(np.abs(np.diff(p_v2, axis=2))))

        drop_raw = (1.0 - mae_v2 / raw_mae) * 100.0 if raw_mae > 1e-12 else 0.0

        print(
            f"{s:3d}dB | {len(tx):4d} | {raw_mae:8.5f} | {mae_v2:10.5f} | "
            f"{-drop_raw:+10.1f}% | {tv_v2:.4f}/{tv_cln:.4f} | {ms_v2:6.2f}",
            flush=True,
        )
        wave_rows.append({
            "sinr_db": s,
            "n_test3_windows": len(tx),
            "raw_mae": f"{raw_mae:.6f}",
            "raw_rmse": f"{raw_rmse:.6f}",
            "cbdnet_mae": f"{mae_v2:.6f}",
            "cbdnet_rmse": f"{rmse_v2:.6f}",
            "mae_drop_vs_raw_pct": f"{drop_raw:.2f}",
            "tv_raw": f"{tv_raw:.6f}",
            "tv_clean30": f"{tv_cln:.6f}",
            "tv_cbdnet": f"{tv_v2:.6f}",
            "neg_frac": f"{neg_v2:.6f}",
            "a4000_ms": f"{ms_v2:.4f}",
            "best_epoch": best_epoch,
            "ckpt_sha256": v2_sha,
        })

    csv_path = log_dir / "preamble_cbdnet_all7sinr_waveform.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(wave_rows[0].keys()))
        w.writeheader()
        w.writerows(wave_rows)
    print(f"\n[ALL DONE] Saved full 7-SINR waveform summary to {csv_path} (sha={v2_sha})", flush=True)


if __name__ == "__main__":
    main()
