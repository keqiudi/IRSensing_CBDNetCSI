"""Read the frozen stage-1 amplitude windows without re-aligning the pairs."""

from collections import defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat


SHARED = Path(__file__).resolve().parent
MANIFEST = SHARED / 'windows_manifest.csv'
WINDOW_SHAPE = (52, 500)
SPLIT_SIZE = {'train': 809, 'val': 228, 'test': 634}
DEBUG_RECORDINGS = {
    'train': ('test2/d1', 'test2/f3', 'test4/z1'),
    'val': ('test2/d4',),
}
DEBUG_SIZE = {'train': 90, 'val': 36}


@dataclass(frozen=True)
class Window:
    recording_id: str
    antenna: int
    activity: int
    noisy_range: tuple[int, int]
    clean_range: tuple[int, int]
    disk: str
    noisy_path: str
    clean_path: str

    @property
    def key(self):
        return f'{self.recording_id}|{self.antenna}|{self.activity}'


def manifest_hash():
    return sha256(MANIFEST.read_bytes()).hexdigest()


def select_windows(split, recordings=None):
    windows = []
    with MANIFEST.open(encoding='utf-8-sig', newline='') as source:
        for row in csv.DictReader(source):
            if row['split'] != split or row['stage1_pair_usable'] != '1':
                continue
            if (row['volunteer'] == 'test3') != (split == 'test'):
                raise ValueError(f'Held-out assignment mismatch for {row["recording_id"]}.')
            if row['window_source'] != 'actionArea' or any(row[field] != '0' for field in (
                'exact_window_byte_match', 'review_total_shift_decrease',
                'exclude_from_paired_supervision', 'exclude_from_paired_metrics',
            )):
                raise ValueError(f'Unexpected usable-window flags for {row["recording_id"]}.')
            windows.append(Window(
                row['recording_id'], int(row['antenna']), int(row['activity']),
                (int(row['reference_start_packet_10db']), int(row['reference_end_packet_10db'])),
                (int(row['paired_start_packet_30db']), int(row['paired_end_packet_30db'])),
                row['disk'], row['mat_10db'], row['mat_30db'],
            ))
    if len(windows) != SPLIT_SIZE[split] or len({item.key for item in windows}) != len(windows):
        raise ValueError(f'Unexpected keys or count for frozen {split} windows.')
    if recordings is not None:
        windows = [item for item in windows if item.recording_id in recordings]
        if {item.recording_id for item in windows} != set(recordings):
            raise ValueError(f'Missing requested recordings in frozen {split} windows.')
    return windows


def debug_windows(split):
    rows = select_windows(split, DEBUG_RECORDINGS[split])
    if len(rows) != DEBUG_SIZE[split]:
        raise ValueError(f'The {split} debug cohort changed.')
    return rows


def read_csi(path):
    matrix = loadmat(path, variable_names=['csi'])['csi']
    if (matrix.dtype != np.float32 or matrix.ndim != 2 or matrix.shape[0] != WINDOW_SHAPE[0]
            or not np.isfinite(matrix).all() or np.any(matrix < 0)):
        raise ValueError(f'Expected finite nonnegative single-precision CSI amplitude in {path}.')
    return matrix


def read_windows(rows):
    roots = json.loads((SHARED / 'disk_paths.json').read_text(encoding='utf-8-sig'))
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row.disk, row.noisy_path, row.clean_path].append((index, row))
    noisy = np.empty((len(rows), *WINDOW_SHAPE), dtype=np.float32)
    clean = np.empty_like(noisy)
    for (disk, noisy_path, clean_path), items in groups.items():
        root = Path(roots[disk]['root'])
        x = read_csi(root / noisy_path)
        y = read_csi(root / clean_path)
        for index, row in items:
            for matrix, bounds, target in ((x, row.noisy_range, noisy), (y, row.clean_range, clean)):
                start, end = bounds
                if not (1 <= start <= end <= matrix.shape[1] and end - start + 1 == WINDOW_SHAPE[1]):
                    raise ValueError(f'Invalid frozen bounds {bounds} for {row.key}.')
                target[index] = matrix[:, start - 1:end]
    return noisy, clean


def read_window_side(rows, side):
    """Read one amplitude domain from the frozen index."""
    if side not in ('noisy', 'clean'):
        raise ValueError(f'Unknown window side {side}.')
    roots = json.loads((SHARED / 'disk_paths.json').read_text(encoding='utf-8-sig'))
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row.disk, getattr(row, f'{side}_path')].append((index, row))
    windows = np.empty((len(rows), *WINDOW_SHAPE), dtype=np.float32)
    for (disk, relative_path), items in groups.items():
        matrix = read_csi(Path(roots[disk]['root']) / relative_path)
        for index, row in items:
            start, end = getattr(row, f'{side}_range')
            if not (1 <= start <= end <= matrix.shape[1] and end - start + 1 == WINDOW_SHAPE[1]):
                raise ValueError(f'Invalid frozen {side} bounds {(start, end)} for {row.key}.')
            windows[index] = matrix[:, start - 1:end]
    return windows


def debug_data():
    started = perf_counter()
    train_rows = debug_windows('train')
    x_train, y_train = read_windows(train_rows)
    scale = float(np.quantile(np.concatenate((x_train, y_train)), 0.999))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('The 99.9th percentile of the training amplitude must be positive.')
    val_rows = debug_windows('val')
    x_val, y_val = read_windows(val_rows)
    return x_train / scale, y_train / scale, x_val, y_val, val_rows, scale, perf_counter() - started


def mat_index(rows):
    return {
        'window_key': np.asarray([row.key for row in rows], dtype=object)[:, None],
        'recording_id': np.asarray([row.recording_id for row in rows], dtype=object)[:, None],
        'antenna': np.asarray([row.antenna for row in rows], dtype=np.int32),
        'activity': np.asarray([row.activity for row in rows], dtype=np.int32),
        'noisy_bounds': np.asarray([row.noisy_range for row in rows], dtype=np.int32),
        'clean_bounds': np.asarray([row.clean_range for row in rows], dtype=np.int32),
    }
