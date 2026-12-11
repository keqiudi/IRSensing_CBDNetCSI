"""Hampel along the carrier axis and generate a parity fixture for MATLAB."""

import argparse

import numpy as np
from scipy.io import savemat

from payload import CARRIERS, ROOT, SINRS, VOLUNTEERS

MAD_TO_SIGMA = 1.482602218505602


def hampel(matrix):
    filtered = matrix.copy()
    for carrier in range(matrix.shape[0]):
        window = matrix[max(0, carrier - 5):carrier + 6]
        median = np.median(window, axis=0)
        mad = np.median(np.abs(window - median), axis=0)
        outlier = np.abs(matrix[carrier] - median) > 3 * (MAD_TO_SIGMA * mad)
        filtered[carrier, outlier] = median[outlier]
    return filtered


def filter_frame(frame):
    # Make each antenna/packet pair a separate column of the 30-row matrix.
    carriers = frame.transpose(1, 0, 2)
    return hampel(carriers.reshape(30, -1)).reshape(carriers.shape).transpose(1, 0, 2)


def cache_dir(sinr, volunteer):
    return ROOT / 'data' / 'action_csi_meanpos' / f'{sinr}dB' / volunteer


def iter_cached_recordings(sinr):
    for volunteer in VOLUNTEERS:
        nonwalk, walk = (7, 4) if volunteer == 'test4' else (5, 3)
        expected = {f'{action}{index}' for action in 'dfsz'
                    for index in range(1, (walk if action == 'z' else nonwalk) + 1)}
        paths = sorted(cache_dir(sinr, volunteer).glob('*.npz'))
        assert {path.stem for path in paths} == expected, (sinr, volunteer)
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                csi, spans, raw_spans, packets_read = (data[key] for key in
                                                       ('csi', 'spans', 'raw_spans', 'packets_read'))
            assert csi.shape == (3, 3, 12, 52, 500) and csi.dtype == np.float64, path
            assert spans.shape == raw_spans.shape == (3, 12, 2), path
            assert np.all(spans[:, :, 1] - spans[:, :, 0] == 499), path
            yield volunteer, path.stem, (csi, spans, raw_spans, packets_read)


def prepare_parity():
    names, matrices = [], []
    for sinr in SINRS:
        for volunteer, window in zip(VOLUNTEERS, (0, 5, 11), strict=True):
            with np.load(cache_dir(sinr, volunteer) / 'd1.npz', allow_pickle=False) as data:
                csi = data['csi']
            for k_index, k in enumerate((1, 10, 35)):
                frame = csi[:, k_index, window, CARRIERS, :]
                matrices.append(frame.transpose(1, 0, 2).reshape(30, 1500))
                names.append(f'{sinr}dB_K{k}_{volunteer}_d1_window{window + 1}')

    edges = np.ones((30, 1500))
    edges[[0, 1, 28, 29], 0] = [12, -5, 8, -9]
    edges[:, 1] = np.arange(30) / 7
    edges[[0, 29], 1] = [-23, 18]
    edges[:, 2] = np.arange(30) % 2
    edges[15, 2] = 100
    names.append('synthetic_truncated_edges_and_zero_mad')
    matrices.append(edges)
    source = np.stack(matrices, axis=2)
    expected = np.stack([hampel(matrix) for matrix in matrices], axis=2)
    savemat(ROOT / 'runtime' / 'hampel_parity_input.mat',
            {'case_names': np.array(names, dtype=object), 'source': source, 'python_filtered': expected})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-parity', action='store_true', required=True)
    parser.parse_args()
    prepare_parity()
