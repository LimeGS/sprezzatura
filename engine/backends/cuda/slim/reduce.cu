// Append to the pinned source at build time. One value per block, with a
// fixed reduction order, so only one FP64 scalar needs to leave the device.
extern "C" __global__ void wf_reduce(int count, const double* in, double* out, int minimum) {
    __shared__ double block[256];
    const unsigned lane = threadIdx.x;
    const unsigned i = blockIdx.x * blockDim.x + lane;
    double value = i < (unsigned)count ? in[i] : (minimum ? 1.0 : 0.0);
    if (minimum && !(value > 0.0 && value <= 1.0)) value = 0.0;
    block[lane] = value;
    __syncthreads();
    for (unsigned span = 128; span; span >>= 1) {
        if (lane < span) {
            double a = block[lane], b = block[lane + span];
            block[lane] = minimum ? fmin(a, b) : a + b;
        }
        __syncthreads();
    }
    if (!lane) out[blockIdx.x] = block[0];
}
