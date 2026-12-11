"""Extract a tier in one ascending pass per Payload file and verify its PNGs."""

import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import struct
import time
import zlib

import numpy as np

from payload import CARRIERS, ROOT, SINRS, VOLUNTEERS, MeanPos, action_spans, labels_path, packet_count, payload_dir, read_packets, transmit

KS = (1, 10, 35)
SIGNATURE = b"\x89PNG\r\n\x1a\n"
CLASSES = {"d": "dun", "f": "fall", "s": "sit", "z": "walk"}
FIELDS = (
    "sinr_db", "k", "split", "sample_id", "volunteer", "label", "action_index",
    "recording", "window", "r0_start", "r0_stop", "r1_start", "r1_stop",
    "r2_start", "r2_stop", "image_path", "clipped_low", "clipped_high",
)


def chunk(kind, payload):
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))


def write_verified_png(path, rgb):
    height, width, channels = rgb.shape
    assert (height, width, channels) == (500, 30, 3) and rgb.dtype == np.uint8
    stream = np.zeros((height, width * 3 + 1), dtype=np.uint8)
    stream[:, 1:] = rgb.reshape(height, -1)
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    encoded = SIGNATURE + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(stream, 3)) + chunk(b"IEND", b"")
    temp = path.with_suffix(".png.part")
    temp.write_bytes(encoded)
    data = temp.read_bytes()
    assert data[:8] == SIGNATURE
    offset = 8
    parsed = {}
    while offset < len(data):
        size, kind = struct.unpack_from(">I4s", data, offset)
        value = data[offset + 8:offset + 8 + size]
        (crc,) = struct.unpack_from(">I", data, offset + 8 + size)
        assert crc == zlib.crc32(kind + value)
        assert kind not in parsed
        parsed[kind] = value
        offset += 12 + size
    assert tuple(parsed) == (b"IHDR", b"IDAT", b"IEND")
    assert struct.unpack(">IIBBBBB", parsed[b"IHDR"]) == (30, 500, 8, 2, 0, 0, 0)
    decoded = np.frombuffer(zlib.decompress(parsed[b"IDAT"]), dtype=np.uint8).reshape(500, 91)
    assert np.all(decoded[:, 0] == 0) and np.array_equal(decoded[:, 1:].reshape(500, 30, 3), rgb)
    os.replace(temp, path)


def inventory(sinr, volunteer):
    directory = payload_dir(sinr, volunteer)
    nonwalk, walk = (7, 4) if volunteer == "test4" else (5, 3)
    expected = {
        f"r{r}_{action}{n}" for r in range(3) for action in CLASSES
        for n in range(1, (walk if action == "z" else nonwalk) + 1)
    }
    actual = {p.stem for p in directory.glob("*.dat")}
    if expected != actual:
        raise ValueError(f"{directory}: missing {sorted(expected - actual)}, extra {sorted(actual - expected)}")
    return {stem[3:] for stem in actual}


def read_windows(path, spans, estimator):
    packets = spans[:, 0, None] + np.arange(500)[None, :]
    unique = np.unique(packets)
    boundaries = np.flatnonzero(np.diff(unique) != 1) + 1
    runs = np.split(unique, boundaries)
    values = np.empty((len(KS), len(unique), 52))
    offset = 0
    with path.open("rb") as stream:
        for run in runs:
            for j in range(0, len(run), 256):
                count = min(256, len(run) - j)
                y = read_packets(stream, int(run[j]), count, symbols=estimator.symbols)
                result = estimator(y)
                for i, k in enumerate(KS):
                    values[i, offset:offset + count] = result[k]
                offset += count
    lookup = np.searchsorted(unique, packets)
    return values[:, lookup, :].transpose(0, 1, 3, 2), len(unique)


def load_or_extract(sinr, volunteer, recording, estimator):
    source_paths = [payload_dir(sinr, volunteer) / f"r{r}_{recording}.dat" for r in range(3)]
    label_paths = [labels_path(sinr, volunteer, path.stem) for path in source_paths]
    source_stats = np.array([[p.stat().st_size, p.stat().st_mtime_ns] for p in source_paths + label_paths], dtype=np.int64)
    archive = ROOT / "data" / "action_csi_meanpos" / f"{sinr}dB" / volunteer / f"{recording}.npz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.is_file():
        with np.load(archive, allow_pickle=False) as data:
            assert np.array_equal(data["source_stats"], source_stats), f"Inputs changed for {archive}"
            return data["csi"], data["spans"], data["raw_spans"], data["packets_read"]
    csi = np.empty((3, len(KS), 12, 52, 500))
    spans = np.empty((3, 12, 2), dtype=np.int64)
    raw_spans = np.empty_like(spans)
    packets_read = np.empty(3, dtype=np.int64)
    for antenna, (source, label) in enumerate(zip(source_paths, label_paths, strict=True)):
        raw_spans[antenna], spans[antenna] = action_spans(label, packet_count(source))
        csi[antenna], packets_read[antenna] = read_windows(source, spans[antenna], estimator)
        assert packets_read[antenna] <= 6000
    temp = archive.with_suffix(".npz.part")
    with temp.open("wb") as stream:
        np.savez(stream, csi=csi, spans=spans, raw_spans=raw_spans,
                 packets_read=packets_read, source_stats=source_stats)
    os.replace(temp, archive)
    return csi, spans, raw_spans, packets_read


def sample_identity(volunteer, recording, window):
    action, take = recording[0], int(recording[1:])
    label = CLASSES[action]
    if action == "z":
        index = 12 * (take - 1) + window
    else:
        if window % 2 == 0:
            label += "_reverse"
        index = 6 * (take - 1) + (window + 1) // 2
    split = "test" if index % 3 == 2 else "train"
    return label, index, split


def make_images(sinr, volunteer, recording, csi, spans, filter_frame=None):
    rows = []
    for k_index, k in enumerate(KS):
        for window in range(1, 13):
            label, index, split = sample_identity(volunteer, recording, window)
            member = f"menb{volunteer[-1]}"
            sample_id = f"{volunteer}/{label}/{index}"
            file_label = label.replace("_reverse", "reverse")
            path = Path("data", "images", f"{sinr}dB_K{k}", split, member, label, f"{file_label}_{index}.png")
            output = ROOT / path
            output.parent.mkdir(parents=True, exist_ok=True)
            frame = csi[:, k_index, window - 1, CARRIERS, :]
            assert frame.shape == (3, 30, 500) and np.isfinite(frame).all()
            if filter_frame is not None:
                frame = filter_frame(frame)
            norm = frame + (0.7 - frame.mean(axis=(1, 2), keepdims=True))
            assert np.allclose(norm.mean(axis=(1, 2)), 0.7, atol=1e-12, rtol=0)
            rgb = np.floor(np.clip(norm, 0, 1) * 255 + 0.5).astype(np.uint8).transpose(2, 1, 0)
            write_verified_png(output, rgb)
            rows.append((sinr, k, split, sample_id, volunteer, label, index, recording, window,
                         *spans[:, window - 1, :].ravel(), path.as_posix(),
                         (norm < 0).sum(), (norm > 1).sum()))
    return rows


def extract_tier(sinr, cached_only=False):
    if cached_only:
        from hampel_cache import filter_frame, iter_cached_recordings

        recordings = iter_cached_recordings(sinr)
    else:
        estimator = MeanPos(transmit(), KS)
        recordings = ((volunteer, recording, load_or_extract(sinr, volunteer, recording, estimator))
                      for volunteer in VOLUNTEERS for recording in sorted(inventory(sinr, volunteer)))
        filter_frame = None
    rows = []
    manifest_path = ROOT / "data" / f"manifest_{sinr}dB.csv"
    reads = 0
    adjusted = 0
    started = time.perf_counter()
    for volunteer, recording, (csi, spans, raw_spans, packets_read) in recordings:
        rows.extend(make_images(sinr, volunteer, recording, csi, spans, filter_frame))
        reads += packets_read.sum()
        adjusted += np.any(raw_spans != spans, axis=-1).sum()
        print(f"{sinr} dB {volunteer}/{recording} {len(rows)//36}/61 recordings, "
              f"{packets_read.sum()} packets, {time.perf_counter()-started:.1f} s", flush=True)
    assert len(rows) == len({row[15] for row in rows}) == 3 * 732
    counts = Counter((row[1], row[2]) for row in rows)
    assert counts == {(k, split): count for k in KS for split, count in (("train", 488), ("test", 244))}
    for k in KS:
        for split, per_class, walks in (("train", 68, 80), ("test", 34, 40)):
            label_counts = Counter(row[5] for row in rows if (row[1], row[2]) == (k, split))
            assert len(label_counts) == 7 and label_counts.pop("walk") == walks
            assert set(label_counts.values()) == {per_class}
    temp = manifest_path.with_suffix(".csv.part")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    os.replace(temp, manifest_path)
    origin = 'cached' if cached_only else 'unique'
    print(f"Verified {sinr} dB: {len(rows)} RGB PNGs, {reads} {origin} packets, {adjusted} adjusted spans", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sinr", type=int, nargs="+", choices=SINRS, required=True)
    parser.add_argument("--cached-hampel", action="store_true", help="Use only cached NPZ files and apply Hampel")
    args = parser.parse_args()
    for tier in args.sinr:
        extract_tier(tier, cached_only=args.cached_hampel)
