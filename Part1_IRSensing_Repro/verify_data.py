"""Cross-check all trial inputs before MATLAB can claim the GPU."""

from collections import Counter
import csv
from pathlib import Path
import struct

from payload import ROOT, SINRS

KS = (1, 10, 35)
EXPECTED = {("test2", "train"): 144, ("test2", "test"): 72,
            ("test3", "train"): 144, ("test3", "test"): 72,
            ("test4", "train"): 200, ("test4", "test"): 100}


def table(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def verify_data():
    global_sets = {}
    audit = []
    for sinr in SINRS:
        manifest = table(ROOT / "data" / f"manifest_{sinr}dB.csv")
        assert len(manifest) == 2196
        for k in KS:
            trial = [row for row in manifest if int(row["k"]) == k]
            counts = Counter((row["volunteer"], row["split"]) for row in trial)
            assert counts == EXPECTED
            identities = {(row["sample_id"], row["split"]) for row in trial}
            assert len(identities) == 732
            global_sets[sinr, k] = identities
            group_dir = ROOT / "data" / "images" / f"{sinr}dB_K{k}"
            manifest_paths = {ROOT / Path(row["image_path"]) for row in trial}
            assert set(group_dir.rglob("*.png")) == manifest_paths
            clip_low = 0
            clip_high = 0
            for row in trial:
                path = ROOT / Path(row["image_path"])
                with path.open("rb") as stream:
                    header = stream.read(29)
                assert header[:16] == b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", path
                assert struct.unpack(">IIBBBBB", header[16:29]) == (30, 500, 8, 2, 0, 0, 0), path
                for r in range(3):
                    assert int(row[f"r{r}_stop"]) - int(row[f"r{r}_start"]) == 499 and int(row[f"r{r}_start"]) >= 1
                clip_low += int(row["clipped_low"])
                clip_high += int(row["clipped_high"])
            audit.append((sinr, k, 488, 244, clip_low, clip_high, len(trial) * 500 * 30 * 3))
    assert all(ids == global_sets[2, 1] for ids in global_sets.values())
    path = ROOT / "results" / "dataset_audit.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sinr_db", "k", "n_train", "n_test", "clipped_low", "clipped_high", "total_pixels"))
        writer.writerows(audit)
    return len(audit)


if __name__ == "__main__":
    print(f"Verified the sample identities, split, packet spans and PNG headers in {verify_data()} groups.")
