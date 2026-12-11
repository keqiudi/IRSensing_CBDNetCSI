"""Read IRSensing Payload packets and reproduce the MATLAB magnitude MRC."""

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import shutil

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
SINRS = (2, 10, 20, 30)
VOLUNTEERS = ("test2", "test3", "test4")
ACTIVE = np.r_[6:32, 33:59]
CARRIERS = np.r_[1, 2, 3:26:2, 26, 27, 28:51:2, 51, 52] - 1
PACKET_BYTES = 250 * 64 * 8
SYMBOL = 240


def payload_dir(sinr, volunteer):
    if sinr in (2, 20):
        base = Path("K:/ghh") / f"{sinr}dB_Payload_CSI_WiFi"
    else:
        base = Path(f"H:/{sinr}dB_WiFi/{sinr}dB_Payload_CSI")
    return base / volunteer / "payload"


def labels_path(sinr, volunteer, stem):
    return Path(f"H:/{sinr}dB_WiFi/actionArea") / volunteer / f"{stem}.mat"


def transmit():
    path = ROOT.parent / "data" / "4turn5_16QAM6000B(64).dat"
    raw = np.fromfile(path, dtype="<c8").reshape(255, 64)
    assert np.array_equal(np.flatnonzero(np.any(raw[5:] != 0, axis=0)), ACTIVE)
    x = np.ascontiguousarray(raw[5:, ACTIVE].T)
    assert x.shape == (52, 250) and np.all(np.isfinite(x) & (x != 0))
    return x


def packet_count(path):
    count, remainder = divmod(path.stat().st_size, PACKET_BYTES)
    assert not remainder and count >= 500, path
    return count


def action_spans(path, n_packets):
    raw = loadmat(path, variable_names=["wave_area"])["wave_area"]
    assert raw.shape == (12, 2) and np.isfinite(raw).all(), path
    assert np.equal(raw, raw.astype(int)).all(), path
    spans = raw.astype(int)
    assert np.all(spans[:, 0] <= spans[:, 1]), path
    for row in spans:
        start, stop = row
        delta = stop - start + 1 - 500
        start += int(np.sign(delta)) * (abs(delta) // 2)
        start = min(max(1, start), n_packets - 499)
        row[:] = start, start + 499
    return raw.astype(int), spans


def read_packets(handle, start, count, carriers=ACTIVE, symbols=None):
    handle.seek((start - 1) * PACKET_BYTES)
    raw = np.fromfile(handle, dtype="<c8", count=count * 250 * 64)
    if raw.size != count * 250 * 64:
        raise OSError(f"Short read in {handle.name} at packet {start}")
    packets = raw.reshape(count, 250, 64)
    if symbols is not None:
        packets = np.take(packets, symbols, axis=1)
    return np.ascontiguousarray(packets[:, :, carriers].transpose(0, 2, 1))


class MeanPos:
    """Magnitude MRC with the four-argument MATLAB meanPos selection."""

    def __init__(self, x, ks, carrier_slice=slice(None)):
        amplitude_bin = np.floor(np.abs(x[0]) * np.float32(100)) / np.float32(100)
        pool = np.flatnonzero(amplitude_bin == np.float32(1.34))
        assert pool.size == 60 and pool[0] == 15
        self.columns = {}
        for k in ks:
            assert 1 <= k <= len(pool)
            # The positions are nonnegative, so floor(v + 0.5) matches MATLAB round.
            positions = np.floor(np.linspace(0, len(pool) - 1, k) + 0.5).astype(int)
            assert np.unique(positions).size == k
            self.columns[k] = pool[positions]
        self.symbols = np.unique(np.concatenate(list(self.columns.values())))
        self.weights = np.zeros((x[carrier_slice].shape[0], len(self.symbols), len(ks)))
        for i, k in enumerate(ks):
            columns = self.columns[k]
            ax = np.abs(x[carrier_slice][:, columns].astype(np.complex128))
            self.weights[:, np.searchsorted(self.symbols, columns), i] = ax / np.sum(ax**2, axis=1, keepdims=True)
        self.ks = tuple(ks)

    def __call__(self, y):
        # GetQualityMatrix promotes selected values to double before GetCSI.
        magnitudes = np.hypot(y.real, y.imag, dtype=np.float64)
        values = np.einsum('pcs,csk->pck', magnitudes, self.weights)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite meanPos CSI')
        return {k: values[..., i] for i, k in enumerate(self.ks)}


def best_indices(distance, count):
    """Find one sorted prefix. MATLAB maxk resolves ties by symbol order."""
    indices = np.argpartition(distance, count - 1, axis=-1)[..., :count]
    scores = np.take_along_axis(distance, indices, axis=-1)
    boundary = scores.max(axis=-1, keepdims=True)
    ties = (distance == boundary).sum(axis=-1) > (scores == boundary).sum(axis=-1)
    if ties.any():
        indices[ties] = np.argsort(distance[ties], axis=-1, kind="stable")[:, :count]
        scores[ties] = np.take_along_axis(distance[ties], indices[ties], axis=-1)
    order = np.lexsort((indices, scores), axis=-1)
    return np.take_along_axis(indices, order, axis=-1)


@lru_cache(maxsize=1)
def matlab_single_abs_kernel():
    matlab = shutil.which("matlab")
    if matlab is None:
        raise RuntimeError("MATLAB R2023b is needed for its exact single-precision complex abs kernel")
    directory = Path(matlab).parent / "win64"
    with os.add_dll_directory(str(directory)):
        library = ctypes.CDLL(str(directory / "libmwmathutil.dll"))
    kernel = getattr(library, "??$Abs@V?$complex@M@std@@@mu@@YAXPEAMPEAV?$complex@M@std@@_K22@Z")
    kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
    kernel.restype = None
    return kernel


def matlab_amplitude(x, y):
    # MATLAB uses Smith's single-precision complex division. Preserve the
    # rounding of each operation before calling the installed R2023b abs kernel.
    real_first = np.abs(x.real) >= np.abs(x.imag)
    larger = np.where(real_first, x.real, x.imag)
    smaller = np.where(real_first, x.imag, x.real)
    ratio = smaller / larger
    divisor = larger + smaller * ratio
    major = np.where(real_first, y.real, y.imag)
    minor = np.where(real_first, y.imag, y.real)
    quotient = np.empty((y.shape[0], y.shape[2], y.shape[1]), dtype=np.complex64)
    quotient.real = ((major + minor * ratio) / divisor).transpose(0, 2, 1)
    quotient.imag = np.where(real_first, (minor - major * ratio) / divisor,
                             (major * ratio - minor) / divisor).transpose(0, 2, 1)
    amplitude = np.empty(quotient.shape, dtype=np.float32)
    matlab_single_abs_kernel()(amplitude.ctypes.data, quotient.ctypes.data, 1, 1, amplitude.size)
    return amplitude


def selected_mrc(x, y, indices, ks):
    shape = y.shape
    sx = np.take_along_axis(np.broadcast_to(x, shape), indices, axis=-1)
    sy = np.take_along_axis(y, indices, axis=-1)
    ax = np.abs(sx.astype(np.complex128))
    ay = np.abs(sy.astype(np.complex128))
    cross = np.cumsum(ax * ay, axis=-1)
    power = np.cumsum(ax * ax, axis=-1)
    return {k: cross[..., k - 1] / power[..., k - 1] for k in ks}


def estimate(x, y, ks, *, quality_one=False):
    assert np.isfinite(y).all(), "Nonfinite Payload sample"
    out = {}
    if 1 in ks:
        out[1] = np.abs(y[..., SYMBOL - 1] / x[:, SYMBOL - 1]).astype(np.float64)
    top_ks = [k for k in ks if k > 1]
    if quality_one:
        top_ks.append(1)
    if top_ks:
        amplitude = matlab_amplitude(x, y)
        # MATLAB reduces in symbol order using a single-precision accumulator.
        if amplitude.shape[-1] == 1:
            mean = np.cumsum(amplitude, axis=1)[:, -1:, :] / np.float32(amplitude.shape[1])
        else:
            mean = amplitude.mean(axis=1, keepdims=True)
        distance = np.ascontiguousarray(np.abs(amplitude - mean).transpose(0, 2, 1))
        # Ranking reciprocal quality also reproduces ties caused by rounding
        # 1/distance to single precision in the MATLAB reference.
        with np.errstate(divide="ignore"):
            distance = -np.float32(1) / distance
        indices = best_indices(distance, max(top_ks))
        selected = selected_mrc(x, y, indices, top_ks)
        if quality_one:
            out["top1"] = selected.pop(1)
        out.update(selected)
    for k, values in out.items():
        assert np.isfinite(values).all(), f"Nonfinite CSI for K={k}"
    return out
