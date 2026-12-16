// Independent, manifest-pinned Fiber9Q inference worker.
// stdin: normalized little-endian FP32 NCDHW, one cube per record.
// stdout: sixteen FP32 NCDHW logits per voxel. stderr: JSON measurements.
#include "fiber9_graph.hpp"

#include <openssl/evp.h>
#ifdef WF_NN_CUDA
#include <cuda_runtime_api.h>
#endif
#include <cfenv>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <iostream>

namespace wf::nn::fiber9 {
namespace {
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 &&
              std::numeric_limits<float>::is_iec559);

std::string digest(std::string_view data) {
    unsigned char bytes[EVP_MAX_MD_SIZE];
    unsigned length = 0;
    require(EVP_Digest(data.data(),data.size(),bytes,&length,EVP_sha256(),nullptr) == 1 && length == 32,
            "SHA256 unavailable");
    const char* digits = "0123456789abcdef";
    std::string hex;
    for (unsigned i = 0; i < length; ++i) {
        hex += digits[bytes[i] >> 4];
        hex += digits[bytes[i] & 15];
    }
    return hex;
}

std::string verified(const std::filesystem::path& path, Size limit, std::string_view expected) {
    require(std::filesystem::is_regular_file(path), "missing regular file " + path.string());
    const auto size = std::filesystem::file_size(path);
    require(size && size <= limit, "invalid file size");
    std::string bytes(Size(size),'\0');
    std::ifstream f(path,std::ios::binary);
    require(f.read(bytes.data(),std::streamsize(size)) && f.peek() == std::char_traits<char>::eof(),
            "incomplete or changing file");
    require(digest(bytes) == expected, "SHA256 mismatch for " + path.filename().string());
    return bytes;
}

Size option(std::string_view arg, Size minimum, Size maximum) {
    Size n = 0;
    const auto end = arg.data()+arg.size();
    const auto result = std::from_chars(arg.data(),end,n);
    require(result.ec == std::errc{} && result.ptr == end && n >= minimum && n <= maximum, "invalid option");
    return n;
}

std::string timings_json(const Timings& timings) {
    std::ostringstream out;
    out << '{';
    bool first = true;
    for (const auto& [name,ms] : timings) {
        if (!first) out << ',';
        out << flow::quote_json(name) << ':' << std::setprecision(9) << ms;
        first = false;
    }
    return out.str()+'}';
}

// A separate synchronized pass attributes cost to operations without inserting
// per-layer barriers into any latency or throughput sample.
void serve(Backend& backend, const Graph& graph, bool cuda, const std::string& checkpoint,
           const std::string& pin, Size warmup, Size repeat, bool profile) {
    std::vector<float> input(graph.input.count());
    const auto length = std::streamsize(input.size()*4);
    for (;;) {
        if (!std::cin.read(reinterpret_cast<char*>(input.data()),length)) {
            if (std::cin.eof() && !std::cin.gcount() && !std::cin.bad()) return;
            throw std::runtime_error("short Fiber9Q input record");
        }
        require(std::isfinite(bf16(quant::peak(input))), "input exceeds BF16 range");
        std::vector<double> latency, forward;
        std::vector<float> output;
        for (Size i = 0; i < warmup+repeat; ++i) {
            const auto start = Clock::now();
            auto x = backend.upload(graph.input,input.data());
            backend.wait();
            const auto begin = Clock::now();
            auto y = graph.forward(std::move(x),nullptr);
            backend.wait();
            const auto ms = milliseconds(begin);
            output = backend.download(y);
            const auto total = milliseconds(start);
            quant::peak(output);
            if (i >= warmup) {
                latency.push_back(total);
                forward.push_back(ms);
            }
        }
        Timings by_op;
        if (profile) {
            auto x = backend.upload(graph.input,input.data());
            backend.wait();
            graph.forward(std::move(x),&by_op);
        }
        std::string peak = "null", steady = "null", device = "null";
#ifdef WF_NN_CUDA
        if (cuda) {
            const auto usage = graph.storage();
            peak = std::to_string(usage[0]);
            steady = std::to_string(usage[1]);
            Size available = 0, total = 0;
            require(cudaMemGetInfo(&available,&total) == cudaSuccess, "cannot read CUDA memory counters");
            device = std::to_string(total-available);
        }
#endif
        std::cout.write(reinterpret_cast<const char*>(output.data()),std::streamsize(output.size()*4));
        std::cout.flush();
        require(bool(std::cout), "failed to write Fiber9Q response");
        std::cerr << "{\"backend\":" << flow::quote_json(backend.describe())
                  << ",\"manifest_sha256\":\"" << pin << "\",\"checkpoint_sha256\":\"" << checkpoint << '"'
                  << ",\"latency_ms\":" << quant::numbers(latency)
                  << ",\"forward_ms\":" << quant::numbers(forward)
                  << ",\"layers_ms\":" << timings_json(by_op)
                  << ",\"quantized\":" << graph.quantized
                  << ",\"accelerated\":" << (cuda ? graph.quantized : 0)
                  << ",\"peak_bytes\":" << peak << ",\"steady_bytes\":" << steady
                  << ",\"device_used_bytes\":" << device << "}\n";
    }
}

void selftest() {
    require(digest("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA256");
    for (unsigned i = 0; i < 256; ++i) {
        if ((i & 127) == 127) continue;
        const float x = decode8(Byte(i));
        require(quant::e4(x) == x, "E4M3 code");
    }
    require(decode8(126) == 448 && decode8(254) == -448 && decode8(1) == 1.f/512, "E4M3 range");
    require(quant::e4(1.0625f) == 1 && quant::e4(1.1875f) == 1.25f, "E4M3 ties");
    require(quant::e2(1.25f) == 1 && quant::e2(5) == 4 && quant::e2(-7) == -6, "E2M1 ties");
    std::vector<float> row(32);
    require(pack_cpu(row,1,true,1) == 0 && quant::peak(row) == 0, "zero activation");
    row.front() = -1;
    require(pack_cpu(row,1,true,1) == 1.f/2688 && row.front() == -2688, "NVFP4 scale");
    auto backend = make_backend("cpu","bf16","last");
    for (bool four : {false,true}) {
        Product p;
        p.four = four;
        p.layer.in = 32;
        p.layer.out = 8;
        Encoding bytes;
        bytes.codes.assign(four ? 128 : 256,0);
        bytes.codes[0] = four ? 0xe2 : 56;
        bytes.smooth.assign(32,1);
        bytes.factor.assign(8,1);
        if (four) {
            bytes.sf.resize(512);
            bytes.sf[sf_at(0,0,32)] = 56;
        }
        p.bind(*backend,false,{},bytes);
        row[0] = 2;
        row[1] = 1;
        auto x = backend->upload({1,32,1,1,1},row.data());
        auto y = backend->download(p.run(*backend,x));
        require(y.size() == 8 && y[0] == (four ? -2.f : 2.f), "packed reference dot");
    }
    std::cout << "Fiber9Q selftest passed\n";
}
} // namespace
} // namespace wf::nn::fiber9

int main(int argc, char** argv) try {
    using namespace wf::nn;
    using namespace wf::nn::fiber9;
    require(std::fegetround() == FE_TONEAREST, "round-to-nearest required");
    if (argc == 2 && std::string_view(argv[1]) == "selftest") {
        selftest();
        return 0;
    }
    require(argc >= 4 && argc <= 8, "usage: sprezzatura-nn-fiber9 MANIFEST MANIFEST_SHA256 DEVICE "
            "[WARMUP [REPEAT [PROFILE [CHECKPOINT_SHA256]]]]");
    const char* external_profile = std::getenv("SPREZZATURA_NN_PROFILE");
    require(!external_profile || std::string_view(external_profile) != "1",
            "unset SPREZZATURA_NN_PROFILE and use the PROFILE argument");
    const std::filesystem::path path(argv[1]);
    const std::string pin(argv[2]), device = std::string_view(argv[3]) == "cuda" ? "cuda:0" : argv[3];
    const auto warmup = argc > 4 ? option(argv[4],0,10000) : 0;
    const auto repeat = argc > 5 ? option(argv[5],1,10000) : 1;
    const bool profile = argc > 6 && option(argv[6],0,1);
    const auto manifest = wf::flow::parse_json(verified(path,16u << 20,pin));
    require(manifest.at("schema").str() == "fiber9q-v1" && manifest.at("model").str() == "fiber9q" &&
            manifest.at("voxel_size_um").number() == 9 && manifest.at("batch").size_value() == 1,
            "incorrect model, resolution or batch");
    const auto& checkpoint = manifest.at("checkpoint_sha256").str();
    require(checkpoint.size() == 64 && checkpoint.find_first_not_of("0123456789abcdef") == std::string::npos &&
            (argc < 8 || checkpoint == argv[7]), "checkpoint SHA256 mismatch");
    const bool cuda = device != "cpu";
    auto backend = make_backend(device,"bf16","last");
    const Graph graph(*backend,manifest,verified(path.parent_path()/"weights.bin",1u << 30,
                                                manifest.at("weights_sha256").str()),cuda);
    serve(*backend,graph,cuda,checkpoint,pin,warmup,repeat,profile);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "sprezzatura-nn-fiber9: " << e.what() << '\n';
    return 1;
}
