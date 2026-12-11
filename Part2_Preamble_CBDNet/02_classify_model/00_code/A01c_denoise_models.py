"""A01c_denoise_models.py
对自动切窗得到的 52x500 前导码 CSI 动作窗，使用最终版 Preamble-CBDNet（CBDNetV2）做全 7 档 SINR 盲去噪推理。
输入: 02_classify_model/02_action_windows/<sinr>_raw/test{2,3,4}/windows_single/*_WIN (52x500 Fortran float32)
输出: 02_classify_model/02_action_windows/<sinr>_PreambleCBDNet/test{2,3,4}/windows_single/*_WIN (52x500 Fortran float32)
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

sys.dont_write_bytecode = True

CLASSIFY_ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(__file__).resolve().parents[2]
for sub in (
    PROJECT / "01_denoising_model/00_common",
    PROJECT / "01_denoising_model/A1_CBDNet/code",
):
    sys.path.insert(0, str(sub))

from cbdnet_v2 import CBDNetV2
from stage1_runtime import count_params, predict, start_cuda

EXPECTED_PARAMS = 3_795_219
DEFAULT_SINRS = ("30dB", "25dB", "20dB", "15dB", "10dB", "5dB", "2dB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Preamble-CBDNet denoising on segmented action windows.")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=PROJECT / "01_denoising_model/A1_CBDNet/checkpoints/v2_all7sinr.pt",
        help="Path to trained Preamble-CBDNet checkpoint (v2_all7sinr.pt).",
    )
    parser.add_argument("--sinrs", nargs="+", default=list(DEFAULT_SINRS))
    parser.add_argument("--out-suffix", default="PreambleCBDNet")
    args = parser.parse_args()

    hw = start_cuda(20261124)
    assert args.ckpt.is_file(), f"Missing checkpoint: {args.ckpt}"
    ckpt_sha = sha256(args.ckpt.read_bytes()).hexdigest()
    saved = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    scale = float(saved["metadata"]["amplitude_scale"])
    assert np.isfinite(scale) and scale > 0

    model = CBDNetV2().cuda()
    model.load_state_dict(saved["states"]["model"], strict=True)
    model.eval()
    n_params = count_params(model)
    assert n_params == EXPECTED_PARAMS, f"Expected {EXPECTED_PARAMS} params, got {n_params}"
    print(f"[A01c] GPU={hw['gpu']} | ckpt={args.ckpt.name} ({ckpt_sha[:12]}) | params={n_params:,} | scale={scale:.9g}", flush=True)

    for sinr_tag in args.sinrs:
        in_root = CLASSIFY_ROOT / "02_action_windows" / f"{sinr_tag}_raw"
        if not in_root.is_dir():
            print(f"[skip] Missing raw windows: {in_root}", flush=True)
            continue

        out_root = CLASSIFY_ROOT / "02_action_windows" / f"{sinr_tag}_{args.out_suffix}"
        rel_paths: list[Path] = []
        windows: list[np.ndarray] = []
        for vol in ("test2", "test3", "test4"):
            win_dir = in_root / vol / "windows_single"
            for p in sorted(win_dir.glob("*_WIN")):
                arr = np.fromfile(p, dtype=np.float32)
                assert arr.size == 52 * 500, f"Unexpected size {arr.size} in {p}"
                w52 = arr.reshape((52, 500), order="F")
                assert np.isfinite(w52).all() and (w52 >= 0).all(), f"Invalid values in {p}"
                rel_paths.append(p.relative_to(in_root))
                windows.append(w52)

        assert len(windows) > 0, f"No windows found under {in_root}"
        raw = np.stack(windows, axis=0)
        estimate, ms_per_win, _timing, wall_s = predict(model, raw, scale)
        assert estimate.shape == raw.shape and np.isfinite(estimate).all()
        n_neg = int(np.count_nonzero(estimate < 0))
        np.maximum(estimate, 0.0, out=estimate)

        if out_root.exists():
            shutil.rmtree(out_root)
        for rel, est in zip(rel_paths, estimate):
            dst = out_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.ascontiguousarray(est.ravel(order="F"), dtype=np.float32).tofile(dst)

        chk = np.fromfile(out_root / rel_paths[0], dtype=np.float32).reshape((52, 500), order="F")
        c0 = float(np.corrcoef(raw[0].ravel(), chk.ravel())[0, 1])
        assert c0 > 0.55, f"{sinr_tag}: round-trip corr too low ({c0:.4f})!"
        print(
            f"[done] {sinr_tag}_{args.out_suffix}: {len(windows)} windows | {ms_per_win:.3f} ms/win | "
            f"wall={wall_s:.1f}s | neg_clipped={n_neg} | corr0={c0:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
