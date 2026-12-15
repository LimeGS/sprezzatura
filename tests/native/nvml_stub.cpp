// Stand-in for the NVIDIA management library. It reports two idle devices.
extern "C" {
struct Utilization { unsigned gpu, memory; };
struct Memory { unsigned long long total, free, used; };
int nvmlInit_v2() { return 0; }
int nvmlShutdown() { return 0; }
int nvmlDeviceGetCount_v2(unsigned* count) { *count = 2; return 0; }
int nvmlDeviceGetHandleByIndex_v2(unsigned index, void** handle) {
    static int devices[2];
    if (index > 1) return 1;
    *handle = &devices[index];
    return 0;
}
int nvmlDeviceGetUtilizationRates(void*, Utilization* u) { *u = {1, 0}; return 0; }
int nvmlDeviceGetMemoryInfo(void*, Memory* m) { *m = {8ULL << 30, 7ULL << 30, 1ULL << 30}; return 0; }
}
