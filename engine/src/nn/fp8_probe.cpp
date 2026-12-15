// sprezzatura-nn-fp8: asks cuDNN whether it runs a 3D convolution with
// FP8 E4M3 tensors on this GPU, and how its time compares with float32 and
// bfloat16. It reports; it changes nothing. Guide: docs/guides/field/native-networks.md
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstdio>
#include <cstdlib>

namespace {

struct Mode {
    const char* name;
    cudnnDataType_t type;
    std::size_t bytes;
};

// Best measured time in milliseconds, or a negative value with the reason on stdout.
double measure(cudnnHandle_t handle, const Mode& mode, bool last, int channels, int width) {
    cudnnTensorDescriptor_t x, y;
    cudnnFilterDescriptor_t filter;
    cudnnConvolutionDescriptor_t conv;
    cudnnCreateTensorDescriptor(&x); cudnnCreateTensorDescriptor(&y);
    cudnnCreateFilterDescriptor(&filter); cudnnCreateConvolutionDescriptor(&conv);
    const int dims[5] = {1, channels, width, width, width}, kernel[5] = {channels, channels, 3, 3, 3};
    const int pad[3] = {1, 1, 1}, unit[3] = {1, 1, 1};
    const int plane = width*width*width;
    const int first[5] = {channels*plane, plane, width*width, width, 1};
    const int final[5] = {channels*plane, 1, width*width*channels, width*channels, channels};
    double best = -1;
    cudnnStatus_t status = cudnnSetTensorNdDescriptor(x, mode.type, 5, dims, last ? final : first);
    if (status == CUDNN_STATUS_SUCCESS) status = cudnnSetTensorNdDescriptor(y, mode.type, 5, dims, last ? final : first);
    if (status == CUDNN_STATUS_SUCCESS)
        status = cudnnSetFilterNdDescriptor(filter, mode.type, last ? CUDNN_TENSOR_NHWC : CUDNN_TENSOR_NCHW, 5, kernel);
    if (status == CUDNN_STATUS_SUCCESS)
        status = cudnnSetConvolutionNdDescriptor(conv, 3, pad, unit, unit, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT);
    if (status == CUDNN_STATUS_SUCCESS) status = cudnnSetConvolutionMathType(conv, CUDNN_TENSOR_OP_MATH);
    if (status == CUDNN_STATUS_SUCCESS) {
        cudnnConvolutionFwdAlgoPerf_t results[CUDNN_CONVOLUTION_FWD_ALGO_COUNT];
        int count = 0;
        status = cudnnFindConvolutionForwardAlgorithm(handle, x, filter, conv, y, CUDNN_CONVOLUTION_FWD_ALGO_COUNT,
                                                      &count, results);
        for (int i = 0; status == CUDNN_STATUS_SUCCESS && i < count; ++i)
            if (results[i].status == CUDNN_STATUS_SUCCESS && (best < 0 || results[i].time < best)) best = results[i].time;
        if (status == CUDNN_STATUS_SUCCESS && best < 0 && count > 0) status = results[0].status;
    }
    if (best < 0) std::printf("%-5s %-13s refused: %s\n", mode.name, last ? "channel-last" : "channel-first",
                              cudnnGetErrorString(status));
    cudnnDestroyTensorDescriptor(x); cudnnDestroyTensorDescriptor(y);
    cudnnDestroyFilterDescriptor(filter); cudnnDestroyConvolutionDescriptor(conv);
    return best;
}

} // namespace

int main(int argc, char** argv) {
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    const int channels = argc > 2 ? std::atoi(argv[2]) : 64, width = argc > 3 ? std::atoi(argv[3]) : 96;
    if (channels < 1 || channels > 1024 || width < 8 || width > 256) {
        std::fprintf(stderr, "usage: sprezzatura-nn-fp8 [DEVICE [CHANNELS [WIDTH]]]\n");
        return 2;
    }
    if (cudaSetDevice(device) != cudaSuccess) { std::fprintf(stderr, "no CUDA device %d\n", device); return 1; }
    cudaDeviceProp properties;
    cudaGetDeviceProperties(&properties, device);
    cudnnHandle_t handle;
    if (cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS) { std::fprintf(stderr, "cuDNN did not start\n"); return 1; }
    std::printf("%s, compute capability %d.%d, cuDNN %zu\n", properties.name, properties.major, properties.minor,
                cudnnGetVersion());
    std::printf("3D convolution 3x3x3, %d channels, %d^3 voxels\n", channels, width);
    const Mode modes[] = {{"fp32", CUDNN_DATA_FLOAT, 4}, {"bf16", CUDNN_DATA_BFLOAT16, 2}, {"fp8", CUDNN_DATA_FP8_E4M3, 1}};
    double fp32 = -1, fp8 = -1, bf16 = -1;
    for (const auto& mode : modes)
        for (const bool last : {false, true}) {
            const double time = measure(handle, mode, last, channels, width);
            if (time < 0) continue;
            std::printf("%-5s %-13s %.3f ms\n", mode.name, last ? "channel-last" : "channel-first", time);
            auto& best = mode.bytes == 4 ? fp32 : mode.bytes == 2 ? bf16 : fp8;
            if (best < 0 || time < best) best = time;
        }
    cudnnDestroy(handle);
    if (fp8 < 0) std::printf("RESULT fp8 3D convolution is not available here\n");
    else std::printf("RESULT fp8 is %.2fx float32 and %.2fx bfloat16\n", fp32/fp8, bf16 > 0 ? bf16/fp8 : 0.0);
    return 0;
}
