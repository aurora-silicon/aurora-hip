"""PyTorch spectral operators backed by unnormalized hipFFT plans."""
import math

import torch


def _shape(x, kind, dims, width):
    if (x.device.type != 'cpu' or x.layout != torch.strided or x.is_nested or x.ndim < 1
            or x.dtype != (torch.float32 if kind == 'rfft' else torch.complex64)):
        raise TypeError('unsupported FFT tensor')
    if kind not in ('fft', 'ifft', 'rfft', 'irfft') or dims not in (1, 2, 3):
        raise ValueError('unsupported FFT operation')
    if x.ndim < dims:
        raise ValueError('insufficient FFT dimensions')
    if x.shape[-1] != (width // 2 + 1 if kind == 'irfft' else width):
        raise ValueError('FFT padding and truncation are unsupported')
    axes = (*x.shape[-dims:-1], width)
    if not x.numel() or any(n <= 0 or n & (n - 1) for n in axes):
        raise ValueError('expected nonempty power-of-two transforms')
    shape = (*x.shape[:-1], width // 2 + 1 if kind == 'rfft' else width)
    if max(x.numel(), math.prod(shape)) > 2**31 - 1:
        raise ValueError('FFT exceeds 32-bit indexing')
    return shape, torch.float32 if kind == 'irfft' else torch.complex64


@torch.library.custom_op('aurora_hip::spectral', mutates_args=())
def spectral(x: torch.Tensor, kind: str, dims: int, width: int) -> torch.Tensor:
    import aurora_array as ar
    from aurora_fft import fft

    shape, dtype = _shape(x, kind, dims, width)
    with ar.Array(x.shape, 'complex64' if x.is_complex() else 'float32') as src, \
            ar.Array(shape, 'float32' if dtype == torch.float32 else 'complex64') as dst:
        packed = torch.from_numpy(src.numpy())
        packed.copy_(x)
        if kind == 'irfft' and dims >= 2:
            # hipFFT expects Hermitian edge columns. PyTorch accepts
            # arbitrary complex values, discarding the anti-Hermitian
            # component when it takes the real part of the inverse.
            for j in (0, width // 2) if width > 1 else (0,):
                edge = x[..., j]
                opposite = edge
                for axis in range(x.ndim - dims, x.ndim - 1):
                    n = x.size(axis)
                    indices = (-torch.arange(n, device=x.device)) % n
                    opposite = opposite.index_select(axis, indices)
                packed[..., j] = 0.5 * edge + 0.5 * opposite.conj()
        fft(src, dst, inverse=kind in ('ifft', 'irfft'), dimensions=dims)
        return torch.from_dlpack(dst)


@spectral.register_fake
def _fake(x, kind, dims, width):
    shape, dtype = _shape(x, kind, dims, width)
    return x.new_empty(shape, dtype=dtype)


def _save(ctx, inputs, output):
    _, ctx.kind, ctx.dims, ctx.width = inputs


def _backward(ctx, grad):
    dims, width = ctx.dims, ctx.width
    if ctx.kind == 'rfft':
        # The adjoint of dropping the upper bins fills them with zero.
        full = torch.nn.functional.pad(grad, (0, width - grad.shape[-1]))
        dx = spectral(full, 'ifft', dims, width).real
    elif ctx.kind == 'irfft':
        # Each interior bin contributes both itself and its conjugate.
        # DC and the last-axis Nyquist column occur only once.
        half = spectral(grad, 'rfft', dims, width)
        weights = grad.new_ones(width // 2 + 1)
        weights[1:-1] = 2
        dx = half * weights
    else:
        dx = spectral(grad, 'ifft' if ctx.kind == 'fft' else 'fft', dims, width)
    return dx, None, None, None


spectral.register_autograd(_backward, setup_context=_save)


def _call(x, kind, dims, size, dim, norm, original, *, nd=False):
    def fallback():
        return original(x, size, dim, norm)

    # A Hermitian input has a real spectrum. Conjugate and exchange
    # forward/inverse normalization to reuse the corresponding real plan.
    hermitian = kind in ('hfft', 'ihfft')
    if hermitian:
        kind = 'irfft' if kind == 'hfft' else 'rfft'
    if (not isinstance(x, torch.Tensor) or x.ndim < dims or x.layout != torch.strided
            or x.device.type != 'cpu' or x.is_nested or torch.is_autocast_enabled('cpu')
            or norm not in (None, 'forward', 'backward', 'ortho')):
        return fallback()
    selected = (dim,) if dims == 1 and not nd else tuple(dim)
    if len(selected) != dims or any(not isinstance(d, int) or not -x.ndim <= d < x.ndim
                                    for d in selected):
        return fallback()
    axes = tuple(d % x.ndim for d in selected)
    if len(set(axes)) != dims:
        return fallback()
    trailing = tuple(range(x.ndim - dims, x.ndim))
    packed = x.movedim(axes, trailing) if axes != trailing else x
    if dims == 1 and not nd:
        width = size
    else:
        if size is not None and (len(size) != dims or any(
                n not in (-1, actual) for n, actual in zip(size[:-1], packed.shape[-dims:-1]))):
            return fallback()
        width = None if size is None or size[-1] == -1 else size[-1]
    if width is None:
        width = 2 * (packed.shape[-1] - 1) if kind == 'irfft' else packed.shape[-1]
    if kind in ('fft', 'ifft') and packed.dtype == torch.float32:
        packed = packed.to(torch.complex64)
    try:
        _shape(packed, kind, dims, width)
    except (TypeError, ValueError):
        return fallback()
    if hermitian:
        if kind == 'irfft':
            packed = packed.conj()
        norm = {'ortho': 'ortho', 'forward': 'backward'}.get(norm, 'forward')
    y = spectral(packed, kind, dims, width)
    if hermitian and kind == 'rfft':
        y = y.conj()
    count = width * math.prod(packed.shape[-dims:-1])
    if norm == 'ortho':
        y = y * (count ** -0.5)
    elif (kind in ('ifft', 'irfft')) != (norm == 'forward'):
        y = y / count
    return y.movedim(trailing, axes) if axes != trailing else y


def _wrapper(name, dims):
    op = getattr(torch.fft, name)
    if dims is None:
        def transform(input, s=None, dim=None, norm=None):
            size = (s,) if isinstance(s, int) else s
            axes = (dim,) if isinstance(dim, int) else dim
            if axes is None:
                axes = tuple(range(-len(size) if size is not None else -input.ndim, 0))
            if not 1 <= len(axes) <= 3:
                return op(input, s, dim, norm)
            return _call(input, name[:-1], len(axes), size, axes, norm, op, nd=True)
    elif dims == 1:
        def transform(input, n=None, dim=-1, norm=None):
            return _call(input, name, 1, n, dim, norm, op)
    else:
        def transform(input, s=None, dim=(-2, -1), norm=None):
            return _call(input, name[:-1], 2, s, dim, norm, op)
    transform.__name__ = 'aurora_' + name
    return transform


FUNCTIONS = {getattr(torch.fft, kind + suffix): _wrapper(kind + suffix, dims)
             for kind in ('fft', 'ifft', 'rfft', 'irfft', 'hfft', 'ihfft')
             for suffix, dims in (('', 1), ('2', 2), ('n', None))}
