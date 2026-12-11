"""Optional native batch kernel for the full Windows disk extraction."""

import ctypes as c

import numpy as np

from payload import ROOT, matlab_single_abs_kernel


class FastMRC:
    def __init__(self, x):
        library = c.CDLL(str(ROOT / "runtime" / "mrc_batch.dll"))
        self.kernel = library.mrc_batch
        self.kernel.argtypes = [c.c_void_p] * 8 + [c.c_size_t, c.c_void_p]
        self.kernel.restype = None
        self.abs_kernel = matlab_single_abs_kernel()
        real_first = np.abs(x.real) >= np.abs(x.imag)
        bigger = np.where(real_first, x.real, x.imag)
        smaller = np.where(real_first, x.imag, x.real)
        self.ratio = np.ascontiguousarray(smaller / bigger)
        self.divisor = np.ascontiguousarray(bigger + smaller * self.ratio)
        self.x_abs = np.ascontiguousarray(np.abs(x.astype(np.complex128)))
        self.swap = np.ascontiguousarray(~real_first, dtype=np.uint32)

    def __call__(self, x, y, ks):
        assert ks == (1, 10, 35) and x.shape == (52, 250)
        assert y.flags.c_contiguous and y.shape[1:] == (52, 250) and np.isfinite(y).all()
        quotient = np.empty_like(y)
        amplitude = np.empty(y.shape, dtype=np.float32)
        out = np.empty((len(y), 52, 3))
        arrays = (y, self.x_abs, self.ratio, self.divisor, self.swap, quotient, amplitude, out)
        self.kernel(*(arr.ctypes.data for arr in arrays), len(y), c.cast(self.abs_kernel, c.c_void_p))
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite input or output in native MRC batch")
        return {k: out[..., j] for j, k in enumerate(ks)}
