"""Bridge dense CPU tensors to the Aurora MIOpen convolution and gradients."""
import ctypes as c
from contextlib import ExitStack, contextmanager
from functools import lru_cache

import torch

from aurora_torch import _backend, _bind, P, I, F, S


class _MIOpen:
    def __init__(self):
        self.runtime = _backend()
        directory = self.runtime.directory
        self.lib = c.CDLL(str(directory / 'libaurora_miopen.so'))
        ref = c.POINTER(P)
        self.create = _bind(self.lib, 'miopenCreate', ref)
        self.destroy = _bind(self.lib, 'miopenDestroy', P)
        self.tensor = _bind(self.lib, 'miopenCreateTensorDescriptor', ref)
        self.set_tensor = _bind(self.lib, 'miopenSet4dTensorDescriptor', P, I, I, I, I, I)
        self.free_tensor = _bind(self.lib, 'miopenDestroyTensorDescriptor', P)
        self.conv = _bind(self.lib, 'miopenCreateConvolutionDescriptor', ref)
        self.init = _bind(self.lib, 'miopenInitConvolutionDescriptor', P, I, I, I, I, I, I, I)
        self.groups = _bind(self.lib, 'miopenSetConvolutionGroupCount', P, I)
        self.free_conv = _bind(self.lib, 'miopenDestroyConvolutionDescriptor', P)
        signature = (P, P, P, P, P, P, P, I, P, P, P, P, S)
        self.forward = _bind(self.lib, 'miopenConvolutionForward', *signature)
        self.data = _bind(self.lib, 'miopenConvolutionBackwardData', *signature)
        self.weights = _bind(self.lib, 'miopenConvolutionBackwardWeights', *signature)
        self.bias = _bind(self.lib, 'miopenConvolutionForwardBias', P, P, P, P, P, P, P)
        self.softmax = _bind(self.lib, 'miopenSoftmaxForward_V2', P, P, P, P, P, P, P, I, I)
        self.dsoftmax = _bind(self.lib, 'miopenSoftmaxBackward_V2', P, P, P, P, P, P, P, P, P, I, I)
        self.pool = _bind(self.lib, 'miopenCreatePoolingDescriptor', ref)
        self.free_pool = _bind(self.lib, 'miopenDestroyPoolingDescriptor', P)
        self.set_pool = _bind(self.lib, 'miopenSet2dPoolingDescriptor', P, I, I, I, I, I, I, I)
        self.pool_type = _bind(self.lib, 'miopenSetPoolingIndexType', P, I)
        self.pool_mode = _bind(self.lib, 'miopenSetPoolingWorkSpaceIndexMode', P, I)
        self.pool_size = _bind(self.lib, 'miopenPoolingGetWorkSpaceSizeV2', P, P, c.POINTER(S))
        self.pool_forward = _bind(self.lib, 'miopenPoolingForward', *([P] * 8), c.c_bool, P, S)
        self.pool_backward = _bind(self.lib, 'miopenPoolingBackward', *([P] * 13))
        self.create_activation = _bind(self.lib, 'miopenCreateActivationDescriptor', ref)
        self.free_activation = _bind(self.lib, 'miopenDestroyActivationDescriptor', P)
        self.set_activation = _bind(self.lib, 'miopenSetActivationDescriptor', P, I, *([c.c_double] * 3))
        self.activate = _bind(self.lib, 'miopenActivationForward', *([P] * 8))
        self.dactivate = _bind(self.lib, 'miopenActivationBackward', *([P] * 12))
        # NCHW descriptors and device pointers are opaque. Momentum and
        # epsilon are doubles even when the tensor elements are FP32.
        bn = (P, I, *([P] * 9))
        self.rms_forward = _bind(self.lib, "miopenT5LayerNormForward", P, I, *([P] * 4), F, *([P] * 4))
        self.rms_backward = _bind(self.lib, "miopenT5LayerNormBackward", P, I, P, S, *([P] * 12))
        self.ln_forward = _bind(self.lib, "miopenLayerNormForward", P, I, *([P] * 6), F, I, *([P] * 6))
        self.ln_backward = _bind(self.lib, "miopenLayerNormBackward", P, I, P, S, *([P] * 10), I, *([P] * 6))
        self.bn_train = _bind(self.lib, 'miopenBatchNormalizationForwardTraining',
                              *bn, c.c_double, P, P, c.c_double, P, P)
        self.bn_eval = _bind(self.lib, 'miopenBatchNormalizationForwardInference',
                             *bn, P, P, c.c_double)
        self.bn_grad = _bind(self.lib, 'miopenBatchNormalizationBackward',
                             P, I, *([P] * 14), c.c_double, P, P)
        self.dbias = _bind(self.lib, 'miopenConvolutionBackwardBias', P, P, P, P, P, P, P)

    @contextmanager
    def session(self, stride=None, padding=None, dilation=None, groups=None):
        with ExitStack() as scope:
            def resource(create, destroy):
                obj = P()
                create(c.byref(obj))
                scope.callback(destroy, obj)
                return obj

            def tensor(t, upload=True):
                desc = resource(self.tensor, self.free_tensor)
                self.set_tensor(desc, 1, *t.shape)  # miopenFloat, packed NCHW
                buf = P()
                self.runtime.malloc(c.byref(buf), t.nbytes)
                scope.callback(self.runtime.free, buf)
                if upload:
                    packed = t.resolve_neg().contiguous()
                    self.runtime.copy(buf, packed.data_ptr(), packed.nbytes, 1)
                return desc, buf

            handle = resource(self.create, self.destroy)
            conv = None
            if stride is not None:
                conv = resource(self.conv, self.free_conv)
                self.init(conv, 0, *padding, *stride, *dilation)
                self.groups(conv, groups)
            yield handle, conv, tensor

    def run(self, x, weight, bias, stride, padding, dilation, groups, shape):
        output = x.new_empty(shape)
        with self.session(stride, padding, dilation, groups) as (handle, conv, tensor):
            src, filt, dst = tensor(x), tensor(weight), tensor(output, False)
            offset = tensor(bias.reshape(1, -1, 1, 1)) if bias is not None else None
            one, zero = F(1), F(0)
            self.forward(handle, c.byref(one), *src, *filt, conv, 1, c.byref(zero), *dst, None, 0)
            if offset:
                self.bias(handle, c.byref(one), *offset, c.byref(zero), *dst)
            self.runtime.copy(output.data_ptr(), dst[1], output.nbytes, 2)
        return output

    def backward(self, x, weight, grad, params, needs):
        with self.session(*params) as (handle, conv, tensor):
            # Pack each required input once before queueing any work.
            dy = tensor(grad)
            w = tensor(weight) if needs[0] else None
            src = tensor(x) if needs[1] else None
            dx = x.new_empty(x.shape) if needs[0] else None
            dw = weight.new_empty(weight.shape) if needs[1] else None
            db = grad.new_empty((1, weight.shape[0], 1, 1)) if needs[2] else None
            outputs = [(t, tensor(t, False)) if t is not None else None for t in (dx, dw, db)]
            one, zero = F(1), F(0)
            for op, arg, output in ((self.data, w, outputs[0]), (self.weights, src, outputs[1])):
                if output:
                    op(handle, c.byref(one), *dy, *arg, conv, 1, c.byref(zero), *output[1], None, 0)
            if outputs[2]:
                self.dbias(handle, c.byref(one), *dy, c.byref(zero), *outputs[2][1])
            for host, (_, device) in filter(None, outputs):
                self.runtime.copy(host.data_ptr(), device, host.nbytes, 2)
        return dx, dw, db.flatten() if db is not None else None


@lru_cache(maxsize=1)
def _miopen():
    return _MIOpen()


def _shape(x, w, bias, stride, padding, dilation, groups):
    for t in (x, w, bias):
        if t is not None and (t.device.type != 'cpu' or t.dtype != torch.float32
                              or t.layout != torch.strided or t.is_nested):
            raise TypeError('expected dense CPU float32 tensors')
    if x.ndim != 4 or w.ndim != 4 or min(*x.shape, *w.shape) <= 0:
        raise ValueError('expected nonempty NCHW input and OIHW weights')
    if groups <= 0 or x.shape[1] != w.shape[1] * groups or w.shape[0] % groups:
        raise ValueError('incompatible channels or groups')
    if bias is not None and bias.shape != (w.shape[0],):
        raise ValueError('expected a bias per output channel')
    if (any(len(pair) != 2 for pair in (stride, padding, dilation))
            or min(*stride, *dilation) < 1 or min(padding) < 0):
        raise ValueError('invalid stride, padding or dilation')
    spatial = [(n + 2 * p - d * (k - 1) - 1) // s + 1
               for n, k, p, d, s in zip(x.shape[2:], w.shape[2:], padding, dilation, stride)]
    if min(spatial) < 1:
        raise ValueError('kernel does not fit padded input')
    if max(*x.shape, *w.shape, *spatial, *stride, *padding, *dilation, groups) > 2**31 - 1:
        raise ValueError('dimensions exceed MIOpen integer range')
    if max(x.numel(), w.numel(), x.shape[0] * w.shape[0] * spatial[0] * spatial[1]) > 2**31 - 1:
        raise ValueError('tensor exceeds MIOpen element limit')
    return x.shape[0], w.shape[0], *spatial


@torch.library.custom_op('aurora_hip::conv2d', mutates_args=())
def _conv(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
          stride: list[int], padding: list[int], dilation: list[int], groups: int) -> torch.Tensor:
    shape = _shape(x, weight, bias, stride, padding, dilation, groups)
    return _miopen().run(x, weight, bias, stride, padding, dilation, groups, shape)


@_conv.register_fake
def _fake(x, weight, bias, stride, padding, dilation, groups):
    return x.new_empty(_shape(x, weight, bias, stride, padding, dilation, groups))


def _save(ctx, inputs, output):
    x, weight, _, *params = inputs
    ctx.params = params
    ctx.save_for_backward(x, weight)


def _backward(ctx, grad):
    x, weight = ctx.saved_tensors
    if not torch.is_grad_enabled():
        dx, dw, db = _miopen().backward(x, weight, grad, ctx.params, ctx.needs_input_grad)
    else:
        # create_graph=True requires differentiable gradient operations.
        dx = (torch.nn.grad.conv2d_input(x.shape, weight, grad, *ctx.params)
              if ctx.needs_input_grad[0] else None)
        dw = (torch.nn.grad.conv2d_weight(x, weight.shape, grad, *ctx.params)
              if ctx.needs_input_grad[1] else None)
        db = grad.sum((0, 2, 3)) if ctx.needs_input_grad[2] else None
    return dx, dw, db, None, None, None, None


_conv.register_autograd(_backward, setup_context=_save)


def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """Apply a batched float32 convolution on Vulkan. First-order gradients use MIOpen."""
    def pair(value):
        return [value, value] if isinstance(value, int) else list(value)
    return _conv(input, weight, bias, pair(stride), pair(padding), pair(dilation), groups)
