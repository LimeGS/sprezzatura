// sprezzatura-nn-fp8: asks cuDNN whether it runs a 3D convolution with
// FP8 E4M3 tensors on this GPU, and how its time compares with float32 and
// bfloat16. It reports; it changes nothing. Guide: docs/guides/field/native-networks.md
#include <cuda_runtime.h>
#include <cudnn.h>

#include <charconv>
#include <cstdio>
#include <limits>
#include <string_view>

namespace {

struct Mode {
    const char* name;
    cudnnDataType_t type;
    std::size_t bytes;
};

bool parse_int(const char* text, int& value, int min_v, int max_v) {
    if (!text) return false;
    const std::string_view sv(text);
    const char* end = sv.data() + sv.size();
    const auto res = std::from_chars(sv.data(), end, value);
    return res.ec == std::errc{} && res.ptr == end && value >= min_v && value <= max_v;
}

// Best measured time in milliseconds, or a negative value with the reason on stdout.
double measure(cudnnHandle_t handle, const Mode& mode, bool last, int channels, int width) {
    cudnnTensorDescriptor_t x = nullptr, y = nullptr;
    cudnnFilterDescriptor_t filter = nullptr;
    cudnnConvolutionDescriptor_t conv = nullptr;
    cudnnStatus_t status = cudnnCreateTensorDescriptor(&x);
    if (status == CUDNN_STATUS_SUCCESS) status = cudnnCreateTensorDescriptor(&y);
    if (status == CUDNN_STATUS_SUCCESS) status = cudnnCreateFilterDescriptor(&filter);
    if (status == CUDNN_STATUS_SUCCESS) status = cudnnCreateConvolutionDescriptor(&conv);
    const int dims[5] = {1, channels, width, width, width}, kernel[5] = {channels, channels, 3, 3, 3};
    const int pad[3] = {1, 1, 1}, unit[3] = {1, 1, 1};
    const int plane = width*width*width;
    const int first[5] = {channels*plane, plane, width*width, width, 1};
    const int final[5] = {channels*plane, 1, width*width*channels, width*channels, channels};
    double best = -1;
    if (status == CUDNN_STATUS_SUCCESS) status = cudnnSetTensorNdDescriptor(x, mode.type, 5, dims, last ? final : first);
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
            if (results[i].status == CUDNN_STATUS_SUCCESS && (best < 0 || double(results[i].time) < best))
                best = double(results[i].time);
        if (status == CUDNN_STATUS_SUCCESS && best < 0 && count > 0) status = results[0].status;
    }
    if (best < 0) std::printf("%-5s %-13s refused: %s\n", mode.name, last ? "channel-last" : "channel-first",
                              cudnnGetErrorString(status));
    if (x) cudnnDestroyTensorDescriptor(x);
    if (y) cudnnDestroyTensorDescriptor(y);
    if (filter) cudnnDestroyFilterDescriptor(filter);
    if (conv) cudnnDestroyConvolutionDescriptor(conv);
    return best;
}

} // namespace

int main(int argc, char** argv) {
    int device = 0, channels = 64, width = 96;
    if (argc > 4 || (argc > 1 && !parse_int(argv[1], device, 0, std::numeric_limits<int>::max())) ||
        (argc > 2 && !parse_int(argv[2], channels, 1, 1024)) ||
        (argc > 3 && !parse_int(argv[3], width, 8, 256))) {
        std::fprintf(stderr, "usage: sprezzatura-nn-fp8 [DEVICE [CHANNELS [WIDTH]]]\n");
        return 2;
    }
    if (cudaSetDevice(device) != cudaSuccess) { std::fprintf(stderr, "no CUDA device %d\n", device); return 1; }
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device) != cudaSuccess) {
        std::fprintf(stderr, "cannot inspect CUDA device %d\n", device);
        return 1;
    }
    cudnnHandle_t handle = nullptr;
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
    if (fp8 <= 0 || fp32 <= 0) std::printf("RESULT fp8 3D convolution is not available here\n");
    else std::printf("RESULT fp8 is %.2fx float32 and %.2fx bfloat16\n", fp32/fp8, bf16 > 0 ? bf16/fp8 : 0.0);
    return 0;
}
