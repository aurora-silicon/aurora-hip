// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>

#ifdef __cplusplus
#include <hip/hip_runtime.h>
#include <hip/library_types.h>
extern "C" {
#else
// The Aurora runtime header itself uses C++ types.
typedef int hipError_t;
typedef int hipDataType;
typedef struct ihipStream_t* hipStream_t;
enum { HIP_R_32F = 0, HIP_R_16F = 2, HIP_R_8U = 8, HIP_R_32I = 10, HIP_R_16BF = 14 };
#endif

// All launches are asynchronous. Unless specified, tensors are contiguous,
// have dtype FP32/FP16/BF16 and live on device. Statistics and optimizer
// state are FP32. Sizes and strides count elements. No workspace is needed.
// CE returns per-row losses. Ignored rows have zero loss and gradient.
// dLogits can alias logits and can be null when computeGrad is zero.
hipError_t auroraCrossEntropyForwardBackward(const void* logits, const int64_t* targets,
                                             float* losses, void* dLogits, hipDataType dtype,
                                             int64_t rows, int64_t vocab, int64_t ignoreIndex,
                                             float labelSmoothing, float gradScale, int computeGrad,
                                             hipStream_t stream);
// Same as auroraCrossEntropyForwardBackward, multiplying gradScale by *gradScaleDev
// on device when gradScaleDev is non-null (eliminates a separate logits.mul_ pass).
hipError_t auroraCrossEntropyForwardBackwardDevScale(
    const void* logits, const int64_t* targets, float* losses, void* dLogits,
    hipDataType dtype, int64_t rows, int64_t vocab, int64_t ignoreIndex,
    float labelSmoothing, float gradScale, const float* gradScaleDev,
    int computeGrad, hipStream_t stream);

// Affine inputs and their gradient outputs are independently optional.
// Backward overwrites parameter gradients as well as dx.
hipError_t auroraRmsNormForward(const void* x, const void* weight, void* y, float* rstd,
                                hipDataType dtype, int64_t rows, int64_t cols, float eps,
                                hipStream_t stream);
hipError_t auroraRmsNormBackward(const void* dy, const void* x, const void* weight,
                                 const float* rstd, void* dx, float* dWeight, hipDataType dtype,
                                 int64_t rows, int64_t cols, hipStream_t stream);
// Fused residual add + RMSNorm: sumOut = residual + addend, normOut = rms_norm(sumOut, weight, eps).
// weight is optional (null means ones). sumOut may alias residual or addend.
// Backward fuses dSumOut = dSumNext + d_rms_norm_dx(dNorm, sumIn, weight, rstd) and overwrites
// dWeight when non-null. dSumNext may be null (zero) and dSumOut may alias dSumNext.
hipError_t auroraResidualRmsNormForward(const void* residual, const void* addend,
                                        const void* weight, void* sumOut, void* normOut,
                                        float* rstd, hipDataType dtype, int64_t rows, int64_t cols,
                                        float eps, hipStream_t stream);
hipError_t auroraResidualRmsNormBackward(const void* dNorm, const void* dSumNext,
                                         const void* sumIn, const void* weight, const float* rstd,
                                         void* dSumOut, float* dWeight, hipDataType dtype,
                                         int64_t rows, int64_t cols, hipStream_t stream);
// Mixed-dtype fused residual add + RMSNorm:
//   Forward: sumOut (residualDtype) = residual + addend (addendDtype);
//            rstd (FP32) = rsqrt(mean(sumOut^2) + eps);
//            normOut (normOutDtype) = sumOut * rstd * weight (weightDtype, optional).
//            sumOut may alias residual, or addend only when residualDtype and addendDtype have
//            the same element width; normOut may alias sumOut (or residual/addend) only when
//            normOutDtype and the aliased tensor's dtype have the same element width.
//   Backward: dSumOut (residualDtype) = dSumNext + d_rms_norm_dx(dNorm, sumIn, weight, rstd);
//             optional dAddendOut (addendDtype) = cast(dSumOut_f32);
//             optional dWeight (FP32) overwritten with parameter gradient.
//             dSumOut may alias dSumNext; dAddendOut may alias dNorm only when addendDtype and
//             dNormDtype have the same element width, and may alias dSumOut (or dSumNext/sumIn)
//             only when addendDtype and residualDtype have the same element width. Cross-width
//             same-base aliases return hipErrorInvalidValue.
hipError_t auroraResidualRmsNormForwardMixed(
    const void* residual, const void* addend, const void* weight,
    void* sumOut, void* normOut, float* rstd,
    hipDataType residualDtype, hipDataType addendDtype,
    hipDataType weightDtype, hipDataType normOutDtype,
    int64_t rows, int64_t cols, float eps, hipStream_t stream);
hipError_t auroraResidualRmsNormBackwardMixed(
    const void* dNorm, const void* dSumNext, const void* sumIn,
    const void* weight, const float* rstd,
    void* dSumOut, void* dAddendOut, float* dWeight,
    hipDataType residualDtype, hipDataType addendDtype,
    hipDataType weightDtype, hipDataType dNormDtype,
    int64_t rows, int64_t cols, hipStream_t stream);
hipError_t auroraLayerNormForward(const void* x, const void* weight, const void* bias, void* y,
                                  float* mean, float* rstd, hipDataType dtype, int64_t rows,
                                  int64_t cols, float eps, hipStream_t stream);
hipError_t auroraLayerNormBackward(const void* dy, const void* x, const void* weight,
                                   const float* mean, const float* rstd, void* dx, float* dWeight,
                                   float* dBias, hipDataType dtype, int64_t rows, int64_t cols,
                                   hipStream_t stream);

hipError_t auroraSwigluForward(const void* gate, const void* up, void* out, hipDataType dtype,
                               int64_t n, hipStream_t stream);
hipError_t auroraSwigluBackward(const void* dout, const void* gate, const void* up, void* dgate,
                                void* dup, hipDataType dtype, int64_t n, hipStream_t stream);
hipError_t auroraSiluForward(const void* x, void* y, hipDataType dtype, int64_t n,
                             hipStream_t stream);
hipError_t auroraSiluBackward(const void* dy, const void* x, void* dx, hipDataType dtype, int64_t n,
                              hipStream_t stream);
hipError_t auroraGeluForward(const void* x, void* y, hipDataType dtype, int64_t n, int tanhApprox,
                             hipStream_t stream);
hipError_t auroraGeluBackward(const void* dy, const void* x, void* dx, hipDataType dtype, int64_t n,
                              int tanhApprox, hipStream_t stream);
hipError_t auroraReluForward(const void* x, void* y, hipDataType dtype, int64_t n,
                             hipStream_t stream);
hipError_t auroraReluBackward(const void* dy, const void* x, void* dx, hipDataType dtype, int64_t n,
                              hipStream_t stream);

// Tables have shape [seq, rotaryDim/2] and the same dtype as x. Layout is
// [batch,heads,seq,headDim] unless bshd. Pairs are split halves unless interleaved.
hipError_t auroraRopeForward(const void* x, const void* cosTable, const void* sinTable, void* y,
                             hipDataType dtype, int64_t batch, int64_t heads, int64_t seq,
                             int64_t headDim, int64_t rotaryDim, int interleaved, int bshd,
                             hipStream_t stream);
hipError_t auroraRopeBackward(const void* dy, const void* cosTable, const void* sinTable, void* dx,
                              hipDataType dtype, int64_t batch, int64_t heads, int64_t seq,
                              int64_t headDim, int64_t rotaryDim, int interleaved, int bshd,
                              hipStream_t stream);

// As in ATen, paddingIdx (-1 disables it) only suppresses gradient updates.
// Backward overwrites a dense FP32 gradWeight for every input dtype.
hipError_t auroraEmbeddingForward(const void* weight, const int64_t* indices, void* out,
                                  hipDataType dtype, int64_t numEmbeddings, int64_t embedDim,
                                  int64_t numIndices, int64_t paddingIdx, hipStream_t stream);
hipError_t auroraEmbeddingBackward(const void* gradOut, const int64_t* indices, void* gradWeight,
                                   hipDataType dtype, int64_t numEmbeddings, int64_t embedDim,
                                   int64_t numIndices, int64_t paddingIdx, hipStream_t stream);

// biasCorrection{1,2} are 1-beta{1,2}^step. gradScale multiplies each gradient.
hipError_t auroraAdamWStep(void* param, const void* grad, float* expAvg, float* expAvgSq,
                           float* masterParam, hipDataType paramDtype, hipDataType gradDtype,
                           int64_t n, float lr, float beta1, float beta2, float eps,
                           float weightDecay, float biasCorrection1, float biasCorrection2,
                           float gradScale, hipStream_t stream);

// Multi-tensor device-step AdamW: up to AURORA_ADAMW_BATCH_MAX tensors sharing
// (paramDtype, gradDtype) in a single graph-capture-safe launch with zero D2H sync.
// When step is non-null, reads the FP32 scalar step directly on device; otherwise
// uses fallbackStep. When lrDevice is non-null, reads FP32 lr on device.
enum { AURORA_ADAMW_BATCH_MAX = 32 };
struct AuroraAdamWTensorDesc {
    void* param;
    const void* grad;
    float* expAvg;
    float* expAvgSq;
    float* masterParam;
    const float* step;
    int64_t n;
};
hipError_t auroraAdamWMultiTensorStep(const struct AuroraAdamWTensorDesc* tensors, int count,
                                      hipDataType paramDtype, hipDataType gradDtype, float lr,
                                      const float* lrDevice, float beta1, float beta2, float eps,
                                      float weightDecay, float fallbackStep, float gradScale,
                                      hipStream_t stream);

// Optional device scale is read at replay time, replacing gradScale.
hipError_t auroraAdamWMultiTensorStepScaled(const struct AuroraAdamWTensorDesc* tensors, int count,
                                      hipDataType paramDtype, hipDataType gradDtype, float lr,
                                      const float* lrDevice, float beta1, float beta2, float eps,
                                      float weightDecay, float fallbackStep, float gradScale, const float* scaleDevice,
                                      hipStream_t stream);

// Multi-tensor foreach helpers (up to AURORA_MULTI_TENSOR_MAX contiguous FP32/FP16/BF16
// tensors per launch, graph-capture safe with zero D2H sync or device allocation).
enum { AURORA_MULTI_TENSOR_MAX = 64 };
struct AuroraMultiTensorItem {
    void* ptr;
    int64_t n;
    int32_t outIndex;
    int32_t pad;
};
// Accumulates squared L2 norm of items[i] into outSquares[items[i].outIndex].
hipError_t auroraMultiTensorNormSq(const struct AuroraMultiTensorItem* items, int count,
                                   hipDataType dtype, float* outSquares, hipStream_t stream);
enum auroraMultiPointwiseOp {
    AURORA_MT_ZERO = 0,
    AURORA_MT_ADD_SCALAR = 1,
    AURORA_MT_SUB_SCALAR = 2,
    AURORA_MT_MUL_SCALAR = 3
};
// Applies an in-place zero/add/sub/mul scalar operation across items[0..count-1].
// When deviceScalar is non-null, reads element 0 of scalarDtype on device.
hipError_t auroraMultiTensorPointwise(const struct AuroraMultiTensorItem* items, int count,
                                      hipDataType dtype, int op, float hostScalar,
                                      const void* deviceScalar, hipDataType scalarDtype,
                                      hipStream_t stream);
// Zero one device float once (auroraFill), accumulate all tensors into it,
// then scale each tensor by min(1, maxNorm/(sqrt(totalNormSq)+1e-6)).
hipError_t auroraGradNormSq(const void* tensor, hipDataType dtype, int64_t n, float* partialOut,
                            hipStream_t stream);
hipError_t auroraScaleInplace(void* tensor, hipDataType dtype, int64_t n, const float* totalNormSq,
                              float maxNorm, hipStream_t stream);

// Cast, copy, fill and where also accept HIP_R_32I, HIP_R_8U and these
// extensions (library_types.h lacks I64 and bool). Bool stores canonical 0/1.
enum { AURORA_R_64I = 24, AURORA_BOOL = 256 };
hipError_t auroraCast(const void* src, void* dst, int srcDtype, int dstDtype, int64_t n,
                      hipStream_t stream);
// Host metadata is copied at launch. Up to 8 axes. Zero input strides
// broadcast. Output elements must be disjoint. For ndim=0 use contiguous n.
hipError_t auroraStridedCopy(const void* src, void* dst, int dtype, int ndim, const int64_t* sizes,
                             const int64_t* srcStrides, const int64_t* dstStrides,
                             int64_t totalElems, hipStream_t stream);
hipError_t auroraFill(void* dst, int dtype, int64_t n, double scalar, hipStream_t stream);
enum auroraBinaryKind {
    AURORA_ADD,
    AURORA_SUB,
    AURORA_MUL,
    AURORA_DIV,
    AURORA_POW,
    AURORA_EQ,
    AURORA_NE,
    AURORA_LT,
    AURORA_LE,
    AURORA_GT,
    AURORA_GE,
    AURORA_MAX,
    AURORA_MIN
};
// Null b selects scalar. Add/sub scale b by alpha. Output is contiguous,
// U8 for comparisons and predicates, otherwise dtype.
hipError_t auroraBinaryOp(const void* a, const void* b, void* out, hipDataType dtype, int op,
                          float alpha, float scalar, int ndim, const int64_t* sizes,
                          const int64_t* aStrides, const int64_t* bStrides, int64_t n,
                          hipStream_t stream);
enum auroraUnaryKind {
    AURORA_NEG,
    AURORA_ABS,
    AURORA_EXP,
    AURORA_LOG,
    AURORA_SQRT,
    AURORA_RSQRT,
    AURORA_SIN,
    AURORA_COS,
    AURORA_TANH,
    AURORA_SIGMOID,
    AURORA_RECIPROCAL,
    AURORA_ISNAN,
    AURORA_ISINF,
    AURORA_CLAMP
};
hipError_t auroraUnaryOp(const void* x, void* out, hipDataType dtype, int op, float lower,
                         float upper, int64_t n, hipStream_t stream);
hipError_t auroraWhere(const uint8_t* cond, const void* x, const void* y, void* out, int dtype,
                       int64_t n, hipStream_t stream);
enum auroraReduceKind {
    AURORA_SUM,
    AURORA_MEAN,
    AURORA_REDUCE_MAX,
    AURORA_REDUCE_MIN,
    AURORA_ARGMAX
};
// Reduce [outer,reduceSize,inner] to [outer,inner]. First index wins ties.
// argIdx is optional for max/min and required for argmax, where dst is optional.
hipError_t auroraReduceAxis(const void* src, void* dst, int64_t* argIdx, hipDataType dtype, int op,
                            int64_t outer, int64_t reduceSize, int64_t inner, hipStream_t stream);
hipError_t auroraSoftmaxForward(const void* x, void* y, hipDataType dtype, int64_t outer,
                                int64_t dimSize, int64_t inner, int logSoftmax, hipStream_t stream);
hipError_t auroraSoftmaxBackward(const void* dy, const void* y, void* dx, hipDataType dtype,
                                 int64_t outer, int64_t dimSize, int64_t inner, int logSoftmax,
                                 hipStream_t stream);

#ifdef __cplusplus
}
#endif

#ifdef AURORA_TRAIN_INTERNAL
namespace aurora::train {
constexpr unsigned block = 256;
struct Layout {
    int64_t sizes[8], a[8], b[8];
    int ndim;
};
struct AdamWBatch {
    AuroraAdamWTensorDesc items[AURORA_ADAMW_BATCH_MAX];
    int64_t chunkEnd[AURORA_ADAMW_BATCH_MAX];
    int64_t chunkElems;
    int count;
    int pad;
};
struct MultiTensorBatch {
    AuroraMultiTensorItem items[AURORA_MULTI_TENSOR_MAX];
    int64_t chunkEnd[AURORA_MULTI_TENSOR_MAX];
    int64_t chunkElems[AURORA_MULTI_TENSOR_MAX];
    int count;
    int pad;
};
enum Kernel {
    CE,
    Norm,
    NormGrad,
    NormGradBias,
    ResidualRmsNorm,
    ResidualRmsNormGrad,
    ResidualRmsNormF32Low,
    ResidualRmsNormGradF32Low,
    ResidualRmsNormMixed,
    ResidualRmsNormGradMixed,
    Activation,
    Rope,
    Embed,
    Adam,
    AdamMulti,
    NormSq,
    MultiNormSq,
    MultiPointwise,
    Scale,
    Convert,
    Copy,
    Fill,
    Binary,
    Unary,
    Where,
    Reduce,
    Softmax,
    RmsHead128,
    RmsHead128Dx,
    ResidualRmsWeight,
    RmsWeight,
    RmsHead64Dx,
    RmsHead64,
    RmsWeight64,
    RopeFull64,
    RopeFull128
};
enum ActivationKind { SwiGLU, SiLU, ReLU, Gelu, GeluTanh };
const void* kernel(Kernel k, int dtype);
} // namespace aurora::train
#endif
