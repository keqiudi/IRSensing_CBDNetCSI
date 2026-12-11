"""Extract the first three annotated actions and measure residual jitter."""

import csv

import numpy as np
from scipy.io import savemat
from scipy.ndimage import median_filter

from payload import ACTIVE, ROOT, MeanPos, action_spans, labels_path, packet_count, payload_dir, read_packets, transmit


def main():
    x = transmit()
    ks = (1, 5, 10, 25, 35)
    volunteer, stem, carrier = "test2", "r0_d1", 7
    rows = []
    for sinr in (10, 2):
        path = payload_dir(sinr, volunteer) / f"{stem}.dat"
        n_packets = packet_count(path)
        raw, _ = action_spans(labels_path(sinr, volunteer, stem), n_packets)
        area = raw[:3]
        start = max(1, int(area[0, 0]) - 200)
        stop = min(n_packets, int(area[-1, 1]) + 200)
        waveform = np.empty((stop - start + 1, len(ks)))
        carrier_slice = slice(carrier - 1, carrier)
        estimate = MeanPos(x, ks, carrier_slice)
        with path.open("rb") as handle:
            for first in range(start, stop + 1, 64):
                size = min(64, stop - first + 1)
                y = read_packets(handle, first, size, ACTIVE[carrier_slice], estimate.symbols)
                out = estimate(y)
                waveform[first - start:first - start + size, :] = np.column_stack([out[k] for k in ks])
        envelope = median_filter(waveform, size=(51, 1), mode="nearest")
        residual = waveform[25:-25] - envelope[25:-25]
        variance = residual.var(axis=0, ddof=1)
        mae = np.abs(residual).mean(axis=0)
        for j, k in enumerate(ks):
            rows.append((sinr, k, volunteer, stem, carrier, start, stop, variance[j], mae[j],
                         100 * (1 - variance[j] / variance[0]), 100 * (1 - mae[j] / mae[0])))
        savemat(ROOT / "data" / f"fig8_{sinr}dB.mat",
                {"packets": np.arange(start, stop + 1), "waveform": waveform,
                 "ks": ks, "area": area, "carrier": carrier})
        print(f"{sinr} dB {volunteer}/{stem}: packets {start}–{stop}, areas {area.tolist()}", flush=True)
    with (ROOT / "results" / "fig8_jitter.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sinr_db", "k", "volunteer", "recording", "carrier", "start", "stop",
                         "residual_variance", "residual_mae", "variance_reduction_pct", "mae_reduction_pct"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
