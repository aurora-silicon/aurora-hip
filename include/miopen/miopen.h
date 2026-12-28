#pragma once
#define AURORA_MIOPEN_GATED_ACTIVATIONS 1

#include <hip/hip_runtime.h>

// Source API for FP32 neural network operations.
using miopenHandle_t = struct miopenHandle*;
using miopenTensorDescriptor_t = struct miopenTensorDescriptor*;
using miopenConvolutionDescriptor_t = struct miopenConvolutionDescriptor*;
using miopenActivationDescriptor_t = struct miopenActivationDescriptor*;
using miopenLRNDescriptor_t = struct miopenLRNDescriptor*;
using miopenPoolingDescriptor_t = struct miopenPoolingDescriptor*;
using miopenAcceleratorQueue_t = hipStream_t;

enum miopenStatus_t {
    miopenStatusSuccess = 0,
    miopenStatusNotInitialized = 1,
    miopenStatusInvalidValue = 2,
    miopenStatusBadParm = 3,
    miopenStatusAllocFailed = 4,
    miopenStatusInternalError = 5,
    miopenStatusNotImplemented = 6,
    miopenStatusUnknownError = 7,
    miopenStatusUnsupportedOp = 8,
    miopenStatusGpuOperationsSkipped = 9,
    miopenStatusVersionMismatch = 10
};
enum miopenTensorOp_t {
    miopenTensorOpAdd = 0, miopenTensorOpMul = 1, miopenTensorOpMin = 2, miopenTensorOpMax = 3
};
enum miopenDataType_t {
    miopenHalf = 0, miopenFloat = 1, miopenInt32 = 2, miopenInt8 = 3,
    miopenBFloat16 = 5, miopenDouble = 6, miopenInt64 = 9
};
enum miopenNormMode_t {
    MIOPEN_ELEMENTWISE_AFFINE = 0, MIOPEN_WEIGHT_BIAS = 1,
    MIOPEN_ELEMENTWISE_AFFINE_FUSED_ADD = 2, MIOPEN_WEIGHT_BIAS_FUSED_ADD = 3,
    MIOPEN_ELEMENTWISE_AFFINE_T5 = 4, MIOPEN_WEIGHT_BIAS_T5 = 5
};
enum miopenBatchNormMode_t { miopenBNPerActivation = 0, miopenBNSpatial = 1 };
enum miopenLRNMode_t { miopenLRNWithinChannel = 0, miopenLRNCrossChannel = 1 };
enum miopenPoolingMode_t {
    miopenPoolingMax = 0, miopenPoolingAverage = 1, miopenPoolingAverageInclusive = 2
};
enum miopenIndexType_t {
    miopenIndexUint8 = 0, miopenIndexUint16 = 1, miopenIndexUint32 = 2, miopenIndexUint64 = 3
};
enum miopenPoolingWorkspaceIndexMode_t {
    miopenPoolingWorkspaceIndexMask = 0, miopenPoolingWorkspaceIndexImage = 1
};
enum miopenActivationMode_t {
    miopenActivationPASTHRU = 0, miopenActivationLOGISTIC = 1, miopenActivationTANH = 2,
    miopenActivationRELU = 3, miopenActivationSOFTRELU = 4, miopenActivationABS = 5,
    miopenActivationPOWER = 6, miopenActivationCLIPPEDRELU = 7, miopenActivationLEAKYRELU = 8,
    miopenActivationELU = 9, miopenActivationCLAMP = 10,
    // Aurora extensions, outside the standard MIOpen range.
    auroraActivationSiLU = 1001, auroraActivationGELU = 1002, auroraActivationGELUTanh = 1003
};
enum miopenSoftmaxAlgorithm_t {
    MIOPEN_SOFTMAX_FAST = 0, MIOPEN_SOFTMAX_ACCURATE = 1, MIOPEN_SOFTMAX_LOG = 2
};
enum miopenSoftmaxMode_t {
    MIOPEN_SOFTMAX_MODE_INSTANCE = 0, MIOPEN_SOFTMAX_MODE_CHANNEL = 1
};
enum miopenConvolutionMode_t {
    miopenConvolution = 0, miopenTranspose = 1, miopenGroupConv = 2, miopenDepthwise = 3
};
enum miopenConvFwdAlgorithm_t {
    miopenConvolutionFwdAlgoGEMM = 0,
    miopenConvolutionFwdAlgoDirect = 1,
    miopenConvolutionFwdAlgoFFT = 2,
    miopenConvolutionFwdAlgoWinograd = 3,
    miopenConvolutionFwdAlgoImplicitGEMM = 5
};
enum miopenConvBwdDataAlgorithm_t {
    miopenConvolutionBwdDataAlgoGEMM = 0,
    miopenConvolutionBwdDataAlgoDirect = 1,
    miopenConvolutionBwdDataAlgoFFT = 2,
    miopenConvolutionBwdDataAlgoWinograd = 3,
    miopenConvolutionBwdDataAlgoImplicitGEMM = 5
};
enum miopenConvBwdWeightsAlgorithm_t {
    miopenConvolutionBwdWeightsAlgoGEMM = 0,
    miopenConvolutionBwdWeightsAlgoDirect = 1,
    miopenConvolutionBwdWeightsAlgoWinograd = 3,
    miopenConvolutionBwdWeightsAlgoImplicitGEMM = 5
};
struct miopenConvAlgoPerf_t {
    union {
        miopenConvFwdAlgorithm_t fwd_algo;
        miopenConvBwdDataAlgorithm_t bwd_data_algo;
        miopenConvBwdWeightsAlgorithm_t bwd_weights_algo;
    };
    float time;
    size_t memory;
};

extern "C" {
const char* miopenGetErrorString(miopenStatus_t error);
miopenStatus_t miopenCreate(miopenHandle_t* handle);
miopenStatus_t miopenCreateWithStream(miopenHandle_t* handle, miopenAcceleratorQueue_t stream);
miopenStatus_t miopenDestroy(miopenHandle_t handle);
miopenStatus_t miopenSetStream(miopenHandle_t handle, miopenAcceleratorQueue_t stream);
miopenStatus_t miopenGetStream(miopenHandle_t handle, miopenAcceleratorQueue_t* stream);

miopenStatus_t miopenCreateTensorDescriptor(miopenTensorDescriptor_t* desc);
miopenStatus_t miopenDestroyTensorDescriptor(miopenTensorDescriptor_t desc);
miopenStatus_t miopenSet4dTensorDescriptor(miopenTensorDescriptor_t desc, miopenDataType_t type,
                                           int n, int c, int h, int w);
miopenStatus_t miopenSet4dTensorDescriptorEx(miopenTensorDescriptor_t desc, miopenDataType_t type,
                                             int n, int c, int h, int w, int ns, int cs, int hs, int ws);
miopenStatus_t miopenGet4dTensorDescriptor(miopenTensorDescriptor_t desc, miopenDataType_t* type,
                                           int* n, int* c, int* h, int* w,
                                           int* ns, int* cs, int* hs, int* ws);
miopenStatus_t miopenSetTensorDescriptor(miopenTensorDescriptor_t desc, miopenDataType_t type,
                                         int rank, const int* dims, const int* strides);
miopenStatus_t miopenSetTensorDescriptorV2(miopenTensorDescriptor_t desc, miopenDataType_t type,
                                           int rank, const size_t* dims, const size_t* strides);
miopenStatus_t miopenGetTensorDescriptor(miopenTensorDescriptor_t desc, miopenDataType_t* type,
                                         int* dims, int* strides);
miopenStatus_t miopenGetTensorDescriptorSize(miopenTensorDescriptor_t desc, int* rank);
miopenStatus_t miopenGetTensorNumBytes(miopenTensorDescriptor_t desc, size_t* bytes);
miopenStatus_t miopenSetTensor(miopenHandle_t handle, const miopenTensorDescriptor_t yDesc,
    void* y, const void* alpha);
miopenStatus_t miopenScaleTensor(miopenHandle_t handle, const miopenTensorDescriptor_t yDesc,
    void* y, const void* alpha);
miopenStatus_t miopenOpTensor(miopenHandle_t handle, miopenTensorOp_t op,
    const void* alpha1, miopenTensorDescriptor_t aDesc, const void* a,
    const void* alpha2, miopenTensorDescriptor_t bDesc, const void* b,
    const void* beta, miopenTensorDescriptor_t cDesc, void* c);
miopenStatus_t miopenTransformTensor(miopenHandle_t handle, const void* alpha,
    miopenTensorDescriptor_t xDesc, const void* x, const void* beta,
    miopenTensorDescriptor_t yDesc, void* y);

miopenStatus_t miopenCreateConvolutionDescriptor(miopenConvolutionDescriptor_t* desc);
miopenStatus_t miopenDestroyConvolutionDescriptor(miopenConvolutionDescriptor_t desc);
miopenStatus_t miopenInitConvolutionDescriptor(miopenConvolutionDescriptor_t desc,
                                              miopenConvolutionMode_t mode, int ph, int pw,
                                              int sh, int sw, int dh, int dw);
miopenStatus_t miopenGetConvolutionDescriptor(miopenConvolutionDescriptor_t desc,
                                             miopenConvolutionMode_t* mode, int* ph, int* pw,
                                             int* sh, int* sw, int* dh, int* dw);
miopenStatus_t miopenSetConvolutionGroupCount(miopenConvolutionDescriptor_t desc, int groups);
miopenStatus_t miopenGetConvolutionGroupCount(miopenConvolutionDescriptor_t desc, int* groups);
miopenStatus_t miopenGetConvolutionForwardOutputDim(miopenConvolutionDescriptor_t conv,
                                                   miopenTensorDescriptor_t xDesc,
                                                   miopenTensorDescriptor_t wDesc,
                                                   int* n, int* c, int* h, int* w);
miopenStatus_t miopenConvolutionForwardGetWorkSpaceSize(miopenHandle_t handle,
    miopenTensorDescriptor_t wDesc, miopenTensorDescriptor_t xDesc,
    miopenConvolutionDescriptor_t conv, miopenTensorDescriptor_t yDesc, size_t* bytes);
miopenStatus_t miopenFindConvolutionForwardAlgorithm(miopenHandle_t handle,
    miopenTensorDescriptor_t xDesc, const void* x, miopenTensorDescriptor_t wDesc, const void* w,
    miopenConvolutionDescriptor_t conv, miopenTensorDescriptor_t yDesc, void* y,
    int requested, int* returned, miopenConvAlgoPerf_t* results, void* workspace,
    size_t bytes, bool exhaustive);
miopenStatus_t miopenConvolutionForward(miopenHandle_t handle, const void* alpha,
    miopenTensorDescriptor_t xDesc, const void* x, miopenTensorDescriptor_t wDesc, const void* w,
    miopenConvolutionDescriptor_t conv, miopenConvFwdAlgorithm_t algo, const void* beta,
    miopenTensorDescriptor_t yDesc, void* y, void* workspace, size_t bytes);
miopenStatus_t miopenConvolutionForwardBias(miopenHandle_t handle, const void* alpha,
    miopenTensorDescriptor_t bDesc, const void* b, const void* beta,
    miopenTensorDescriptor_t yDesc, void* y);
miopenStatus_t miopenConvolutionBackwardDataGetWorkSpaceSize(miopenHandle_t handle,
    miopenTensorDescriptor_t dyDesc, miopenTensorDescriptor_t wDesc,
    miopenConvolutionDescriptor_t conv, miopenTensorDescriptor_t dxDesc, size_t* bytes);
miopenStatus_t miopenConvolutionBackwardWeightsGetWorkSpaceSize(miopenHandle_t handle,
    miopenTensorDescriptor_t dyDesc, miopenTensorDescriptor_t xDesc,
    miopenConvolutionDescriptor_t conv, miopenTensorDescriptor_t dwDesc, size_t* bytes);
miopenStatus_t miopenFindConvolutionBackwardDataAlgorithm(miopenHandle_t handle,
    miopenTensorDescriptor_t dyDesc, const void* dy, miopenTensorDescriptor_t wDesc, const void* w,
    miopenConvolutionDescriptor_t conv, miopenTensorDescriptor_t dxDesc, void* dx,
    int requested, int* returned, miopenConvAlgoPerf_t* results, void* workspace,
    size_t bytes, bool exhaustive);
miopenStatus_t miopenFindConvolutionBackwardWeightsAlgorithm(miopenHandle_t handle,
    miopenTensorDescriptor_t dyDesc, const void* dy, miopenTensorDescriptor_t xDesc, const void* x,
    miopenConvolutionDescriptor_t conv, miopenTensorDescriptor_t dwDesc, void* dw,
    int requested, int* returned, miopenConvAlgoPerf_t* results, void* workspace,
    size_t bytes, bool exhaustive);
miopenStatus_t miopenConvolutionBackwardData(miopenHandle_t handle, const void* alpha,
    miopenTensorDescriptor_t dyDesc, const void* dy, miopenTensorDescriptor_t wDesc, const void* w,
    miopenConvolutionDescriptor_t conv, miopenConvBwdDataAlgorithm_t algo, const void* beta,
    miopenTensorDescriptor_t dxDesc, void* dx, void* workspace, size_t bytes);
miopenStatus_t miopenConvolutionBackwardWeights(miopenHandle_t handle, const void* alpha,
    miopenTensorDescriptor_t dyDesc, const void* dy, miopenTensorDescriptor_t xDesc, const void* x,
    miopenConvolutionDescriptor_t conv, miopenConvBwdWeightsAlgorithm_t algo, const void* beta,
    miopenTensorDescriptor_t dwDesc, void* dw, void* workspace, size_t bytes);
miopenStatus_t miopenConvolutionBackwardBias(miopenHandle_t handle, const void* alpha,
    miopenTensorDescriptor_t dyDesc, const void* dy, const void* beta,
    miopenTensorDescriptor_t dbDesc, void* db);
miopenStatus_t miopenSoftmaxForward_V2(miopenHandle_t handle, const void* alpha,
    miopenTensorDescriptor_t xDesc, const void* x, const void* beta,
    miopenTensorDescriptor_t yDesc, void* y, miopenSoftmaxAlgorithm_t algorithm,
    miopenSoftmaxMode_t mode);
miopenStatus_t miopenSoftmaxBackward_V2(miopenHandle_t handle, const void* alpha,
    miopenTensorDescriptor_t yDesc, const void* y, miopenTensorDescriptor_t dyDesc, const void* dy,
    const void* beta, miopenTensorDescriptor_t dxDesc, void* dx, miopenSoftmaxAlgorithm_t algorithm,
    miopenSoftmaxMode_t mode);

miopenStatus_t miopenCreateActivationDescriptor(miopenActivationDescriptor_t* desc);
miopenStatus_t miopenDestroyActivationDescriptor(miopenActivationDescriptor_t desc);
miopenStatus_t miopenSetActivationDescriptor(miopenActivationDescriptor_t desc,
    miopenActivationMode_t mode, double activAlpha, double activBeta, double activGamma);
miopenStatus_t miopenGetActivationDescriptor(miopenActivationDescriptor_t desc,
    miopenActivationMode_t* mode, double* activAlpha, double* activBeta, double* activGamma);
miopenStatus_t miopenActivationForward(miopenHandle_t handle, miopenActivationDescriptor_t desc,
    const void* alpha, miopenTensorDescriptor_t xDesc, const void* x, const void* beta,
    miopenTensorDescriptor_t yDesc, void* y);
miopenStatus_t miopenActivationBackward(miopenHandle_t handle, miopenActivationDescriptor_t desc,
    const void* alpha, miopenTensorDescriptor_t yDesc, const void* y,
    miopenTensorDescriptor_t dyDesc, const void* dy, miopenTensorDescriptor_t xDesc, const void* x,
    const void* beta, miopenTensorDescriptor_t dxDesc, void* dx);

miopenStatus_t miopenCreateLRNDescriptor(miopenLRNDescriptor_t* desc);
miopenStatus_t miopenDestroyLRNDescriptor(miopenLRNDescriptor_t desc);
miopenStatus_t miopenSetLRNDescriptor(miopenLRNDescriptor_t desc, miopenLRNMode_t mode,
    unsigned window, double alpha, double beta, double k);
miopenStatus_t miopenGetLRNDescriptor(miopenLRNDescriptor_t desc, miopenLRNMode_t* mode,
    unsigned* window, double* alpha, double* beta, double* k);
miopenStatus_t miopenLRNGetWorkSpaceSize(miopenTensorDescriptor_t yDesc, size_t* bytes);
miopenStatus_t miopenLRNForward(miopenHandle_t handle, miopenLRNDescriptor_t desc,
    const void* alpha, miopenTensorDescriptor_t xDesc, const void* x, const void* beta,
    miopenTensorDescriptor_t yDesc, void* y, bool do_backward, void* workspace);
miopenStatus_t miopenLRNBackward(miopenHandle_t handle, miopenLRNDescriptor_t desc,
    const void* alpha, miopenTensorDescriptor_t yDesc, const void* y,
    miopenTensorDescriptor_t dyDesc, const void* dy, miopenTensorDescriptor_t xDesc, const void* x,
    const void* beta, miopenTensorDescriptor_t dxDesc, void* dx, const void* workspace);

miopenStatus_t miopenCreatePoolingDescriptor(miopenPoolingDescriptor_t* desc);
miopenStatus_t miopenDestroyPoolingDescriptor(miopenPoolingDescriptor_t desc);
miopenStatus_t miopenSetPoolingIndexType(miopenPoolingDescriptor_t desc, miopenIndexType_t type);
miopenStatus_t miopenGetPoolingIndexType(miopenPoolingDescriptor_t desc, miopenIndexType_t* type);
miopenStatus_t miopenSetPoolingWorkSpaceIndexMode(miopenPoolingDescriptor_t desc,
    miopenPoolingWorkspaceIndexMode_t mode);
miopenStatus_t miopenGetPoolingWorkSpaceIndexMode(miopenPoolingDescriptor_t desc,
    miopenPoolingWorkspaceIndexMode_t* mode);
miopenStatus_t miopenSet2dPoolingDescriptor(miopenPoolingDescriptor_t desc, miopenPoolingMode_t mode,
    int kh, int kw, int ph, int pw, int sh, int sw);
miopenStatus_t miopenGet2dPoolingDescriptor(miopenPoolingDescriptor_t desc, miopenPoolingMode_t* mode,
    int* kh, int* kw, int* ph, int* pw, int* sh, int* sw);
miopenStatus_t miopenGetPoolingForwardOutputDim(miopenPoolingDescriptor_t desc,
    miopenTensorDescriptor_t x, int* n, int* c, int* h, int* w);
miopenStatus_t miopenPoolingGetWorkSpaceSize(miopenTensorDescriptor_t y, size_t* bytes);
miopenStatus_t miopenPoolingGetWorkSpaceSizeV2(miopenPoolingDescriptor_t desc,
    miopenTensorDescriptor_t y, size_t* bytes);
miopenStatus_t miopenPoolingForward(miopenHandle_t handle, miopenPoolingDescriptor_t desc,
    const void* alpha, miopenTensorDescriptor_t xDesc, const void* x, const void* beta,
    miopenTensorDescriptor_t yDesc, void* y, bool do_backward, void* workspace, size_t bytes);
miopenStatus_t miopenPoolingBackward(miopenHandle_t handle, miopenPoolingDescriptor_t desc,
    const void* alpha, miopenTensorDescriptor_t yDesc, const void* y,
    miopenTensorDescriptor_t dyDesc, const void* dy, miopenTensorDescriptor_t xDesc, const void* x,
    const void* beta, miopenTensorDescriptor_t dxDesc, void* dx, void* workspace);

miopenStatus_t miopenDeriveBNTensorDescriptor(miopenTensorDescriptor_t derived,
    miopenTensorDescriptor_t x, miopenBatchNormMode_t mode);
miopenStatus_t miopenBatchNormalizationForwardTraining(miopenHandle_t handle, miopenBatchNormMode_t mode,
    void* alpha, void* beta, miopenTensorDescriptor_t xDesc, const void* x,
    miopenTensorDescriptor_t yDesc, void* y, miopenTensorDescriptor_t bnDesc, void* scale, void* bias,
    double factor, void* runningMean, void* runningVariance, double epsilon,
    void* savedMean, void* savedInvVariance);
miopenStatus_t miopenBatchNormalizationForwardInference(miopenHandle_t handle, miopenBatchNormMode_t mode,
    void* alpha, void* beta, miopenTensorDescriptor_t xDesc, const void* x,
    miopenTensorDescriptor_t yDesc, void* y, miopenTensorDescriptor_t bnDesc, void* scale, void* bias,
    void* estimatedMean, void* estimatedVariance, double epsilon);
miopenStatus_t miopenBatchNormalizationBackward(miopenHandle_t handle, miopenBatchNormMode_t mode,
    const void* alphaData, const void* betaData, const void* alphaParam, const void* betaParam,
    miopenTensorDescriptor_t xDesc, const void* x, miopenTensorDescriptor_t dyDesc, const void* dy,
    miopenTensorDescriptor_t dxDesc, void* dx, miopenTensorDescriptor_t bnDesc, const void* scale,
    void* dScale, void* dBias, double epsilon, const void* savedMean, const void* savedInvVariance);

miopenStatus_t miopenLayerNormForward(miopenHandle_t handle, miopenNormMode_t mode,
    miopenTensorDescriptor_t xDesc, const void* x, miopenTensorDescriptor_t weightDesc,
    const void* weight, miopenTensorDescriptor_t biasDesc, const void* bias, float epsilon,
    int32_t normalized_dim, miopenTensorDescriptor_t yDesc, void* y,
    miopenTensorDescriptor_t meanDesc, void* mean, miopenTensorDescriptor_t rstdDesc, void* rstd);
miopenStatus_t miopenGetLayerNormBackwardWorkspaceSize(miopenHandle_t handle, miopenNormMode_t mode,
    miopenTensorDescriptor_t dyDesc, miopenTensorDescriptor_t xDesc, miopenTensorDescriptor_t weightDesc,
    miopenTensorDescriptor_t meanDesc, miopenTensorDescriptor_t rstdDesc, int32_t normalized_dim,
    miopenTensorDescriptor_t dxDesc, miopenTensorDescriptor_t dwDesc, miopenTensorDescriptor_t dbDesc,
    size_t* sizeInBytes);
miopenStatus_t miopenLayerNormBackward(miopenHandle_t handle, miopenNormMode_t mode,
    void* workspace, size_t workspaceSizeInBytes, miopenTensorDescriptor_t dyDesc, const void* dy,
    miopenTensorDescriptor_t xDesc, const void* x, miopenTensorDescriptor_t weightDesc, const void* weight,
    miopenTensorDescriptor_t meanDesc, const void* mean, miopenTensorDescriptor_t rstdDesc, const void* rstd,
    int32_t normalized_dim, miopenTensorDescriptor_t dxDesc, void* dx,
    miopenTensorDescriptor_t dwDesc, void* dw, miopenTensorDescriptor_t dbDesc, void* db);

miopenStatus_t miopenT5LayerNormForward(miopenHandle_t handle, miopenNormMode_t mode,
    miopenTensorDescriptor_t xDesc, const void* x, miopenTensorDescriptor_t weightDesc,
    const void* weight, float epsilon, miopenTensorDescriptor_t yDesc, void* y,
    miopenTensorDescriptor_t rstdDesc, void* rstd);
miopenStatus_t miopenGetT5LayerNormBackwardWorkspaceSize(miopenHandle_t handle, miopenNormMode_t mode,
    miopenTensorDescriptor_t dyDesc, miopenTensorDescriptor_t xDesc, miopenTensorDescriptor_t weightDesc,
    miopenTensorDescriptor_t rstdDesc, miopenTensorDescriptor_t dxDesc, miopenTensorDescriptor_t dwDesc,
    size_t* sizeInBytes);
miopenStatus_t miopenT5LayerNormBackward(miopenHandle_t handle, miopenNormMode_t mode,
    void* workspace, size_t workspaceSizeInBytes, miopenTensorDescriptor_t dyDesc, const void* dy,
    miopenTensorDescriptor_t xDesc, const void* x, miopenTensorDescriptor_t weightDesc, const void* weight,
    miopenTensorDescriptor_t rstdDesc, const void* rstd, miopenTensorDescriptor_t dxDesc, void* dx,
    miopenTensorDescriptor_t dwDesc, void* dw);
}
