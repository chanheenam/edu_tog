"""Compatibility helpers for legacy CuPy CUDA kernel APIs."""
import cupy as cp

try:
    from cupy.util import memoize
except (ImportError, AttributeError):
    from cupy._util import memoize


class _CudaKernel:
    """Mimics compile_with_cache().get_function() for CuPy 13+."""

    def __init__(self, raw_kernel):
        self._raw_kernel = raw_kernel

    def __call__(self, grid=None, block=None, args=(), shared_mem=0, stream=None):
        if grid is None or block is None:
            raise ValueError('grid and block are required')
        if stream is not None and hasattr(stream, 'ptr'):
            stream = stream.ptr
        self._raw_kernel(grid, block, args, shared_mem=shared_mem, stream=stream)


def compile_kernel(kernel_name, code, options=()):
    if hasattr(cp.cuda, 'compile_with_cache'):
        return cp.cuda.compile_with_cache(code, options=options).get_function(kernel_name)
    return _CudaKernel(cp.RawKernel(code, kernel_name, options=options or ()))
