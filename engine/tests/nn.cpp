// Checkpoint reader and NPZ writer of the native model worker.
#include "npz.hpp"
#include "pth.hpp"
#include "tensor.hpp"
#include "backbone.hpp"
#include "kernels_ridge.hpp"
#include "kernels_surface.hpp"
#include "serve.hpp"
#include "wf/json.hpp"

#include <cmath>
#include <cstring>
#include <cstdlib>
#include <sys/socket.h>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace wf::nn;

namespace {

void check(bool ok, const std::string& text) {
    if (!ok) throw std::runtime_error(text);
}

using Bytes = std::string;

void put(Bytes& out, std::uint64_t value, int bytes) {
    for (int i = 0; i < bytes; ++i) out.push_back(char(value >> (8*i)));
}

std::uint32_t crc32(const Bytes& data) {
    std::uint32_t crc = 0xffffffffu;
    for (const unsigned char c : data) {
        crc ^= c;
        for (int i = 0; i < 8; ++i) crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

// A stored zip archive, as torch.save writes it.
Bytes zip(const std::vector<std::pair<std::string, Bytes>>& members, int method = 0) {
    Bytes out, directory;
    for (const auto& [name, data] : members) {
        const auto offset = out.size();
        const auto header = [&](Bytes& to, bool central) {
            put(to, central ? 0x02014b50 : 0x04034b50, 4);
            if (central) put(to, 20, 2);
            put(to, 20, 2); put(to, 0, 2); put(to, std::uint64_t(method), 2); put(to, 0, 4);
            put(to, crc32(data), 4); put(to, data.size(), 4); put(to, data.size(), 4);
            put(to, name.size(), 2); put(to, 0, 2);
            if (central) { put(to, 0, 2); put(to, 0, 2); put(to, 0, 2); put(to, 0, 4); put(to, offset, 4); }
            to += name;
        };
        header(out, false);
        out += data;
        header(directory, true);
    }
    const auto start = out.size();
    out += directory;
    put(out, 0x06054b50, 4); put(out, 0, 4); put(out, members.size(), 2); put(out, members.size(), 2);
    put(out, directory.size(), 4); put(out, start, 4); put(out, 0, 2);
    return out;
}

void text(Bytes& p, const std::string& s) { p.push_back('X'); put(p, s.size(), 4); p += s; }
void number(Bytes& p, int v) { p.push_back('K'); p.push_back(char(v)); }

// {"model": OrderedDict-free dict {"a.weight": tensor [2, 3], "b": transposed view}, "step": 7,
//  "name": "tiny", "danger": os.system("true") left unevaluated}
Bytes pickle() {
    Bytes p("\x80\x02}(", 4);
    text(p, "model");
    p += "}(";
    const auto tensor = [&](const std::string& key, int offset, int d0, int d1, int s0, int s1) {
        text(p, key);
        p += "ctorch._utils\n_rebuild_tensor_v2\n((";
        text(p, "storage");
        p += "ctorch\nFloatStorage\n";
        text(p, "0"); text(p, "cpu"); number(p, 6);
        p += "tQ";
        number(p, offset);
        p.push_back('('); number(p, d0); number(p, d1); p.push_back('t');
        p.push_back('('); number(p, s0); number(p, s1); p.push_back('t');
        p += "\x89" "ccollections\nOrderedDict\n)RtR";
    };
    tensor("a.weight", 0, 2, 3, 3, 1);
    tensor("b", 0, 3, 2, 1, 3);  // The transpose of a.weight, not contiguous.
    p.push_back('u');
    text(p, "step"); number(p, 7);
    text(p, "name"); text(p, "tiny");
    text(p, "danger");
    p += "cos\nsystem\n(";
    text(p, "true");
    p += "tR";
    p += "u.";
    return p;
}

void write(const std::filesystem::path& file, const Bytes& data) {
    std::ofstream(file, std::ios::binary).write(data.data(), std::streamsize(data.size()));
}

bool refused(const std::filesystem::path& file) {
    try { read_checkpoint(file, [](const std::string&) { return true; }); } catch (const std::exception&) { return true; }
    return false;
}

// Exercise the probe without a checkpoint. The response is small enough for a socket buffer.
wf::flow::Json probe() {
    const int saved = ::dup(0);
    int pair[2];
    check(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "identity socket");
    check(::dup2(pair[0], 0) == 0, "identity descriptor");
    check(command({"--winding-identity", "compile", "cpu"}) == 0, "identity response");
    ::close(pair[0]);
    if (saved >= 0) {
        check(::dup2(saved, 0) == 0, "restore stdin");
        ::close(saved);
    }
    unsigned char header[4];
    check(::recv(pair[1], header, 4, MSG_WAITALL) == 4, "identity length");
    std::size_t n = 0;
    for (int i = 0; i < 4; ++i) n |= std::size_t(header[i]) << (8*i);
    check(n > 0 && n <= 65536, "bounded identity");
    std::string data(n, '\0');
    check(::recv(pair[1], data.data(), n, MSG_WAITALL) == static_cast<ssize_t>(n), "identity body");
    ::close(pair[1]);
    return wf::flow::parse_json(data);
}

void verify_identity() {
    ::unsetenv("SPREZZATURA_NN_CHECKPOINT_SHA256");
    ::unsetenv("SPREZZATURA_NN_PRECISION");
    ::unsetenv("SPREZZATURA_NN_LAYOUT");
    ::unsetenv("SPREZZATURA_NN_SURFACE_INPUT");
    const auto info = probe();
    const auto& profile = info.at("devices").at("cpu");
    check(info.at("schema").str() == "sprezzatura-winding-identity-v1" &&
          info.at("implementation_sha256").str().size() == 64, "native identity");
    const auto expected = profile.at("profile_sha256").str();
    check(expected.size() == 64 && profile.at("precision").str() == "fp32" &&
          profile.at("engine").str() == "native" && profile.at("requested_engine").str() == "compile" &&
          profile.at("layout").str() == "first" && profile.at("surface_input").str() == "scaled" &&
          probe().dump() == info.dump(), "stable native profile");
    ::setenv("SPREZZATURA_NN_SURFACE_INPUT", "raw", 1);
    const auto raw = probe();
    check(raw.at("devices").at("cpu").at("surface_input").str() == "raw" &&
          raw.at("devices").at("cpu").at("profile_sha256").str() != expected &&
          raw.at("implementation_sha256").str() != info.at("implementation_sha256").str(),
          "identity binds raw CT");
    ::unsetenv("SPREZZATURA_NN_SURFACE_INPUT");
    ::setenv("SPREZZATURA_NN_CHECKPOINT_SHA256", SURFACE_V3, 1);
    authenticate_checkpoint(SURFACE_V3);
    const auto v3 = probe();
    check(v3.at("devices").at("cpu").at("surface_input").str() == "zscore_nonzero" &&
          v3.at("devices").at("cpu").at("profile_sha256").str() != expected,
          "WSM v3 identity binds nonzero normalization");
    for (const auto* scale : {"raw", "scaled"}) {
        ::setenv("SPREZZATURA_NN_SURFACE_INPUT", scale, 1);
        bool denied = false;
        try { command({"--winding-identity", "compile", "cpu"}); }
        catch (const std::runtime_error& e) { denied = std::string(e.what()).find("zscore_nonzero") != std::string::npos; }
        check(denied, "legacy normalization must not override WSM v3");
    }
    ::unsetenv("SPREZZATURA_NN_SURFACE_INPUT");
    ::unsetenv("SPREZZATURA_NN_CHECKPOINT_SHA256");
    ::setenv("SPREZZATURA_NN_PRECISION", "bf16", 1);
    check(probe().at("devices").at("cpu").at("profile_sha256").str() != expected, "profile binds precision");
    bool rejected = false;
    try {
        command({"winding-surface", "cpu", "missing.pth", ".", "--stream", "2", "1", "none", "1",
                 "compile", expected});
    } catch (const std::runtime_error& e) {
        rejected = std::string(e.what()) == "winding backend differs from the requested profile";
    }
    ::unsetenv("SPREZZATURA_NN_PRECISION");
    check(rejected, "the live worker verifies its profile before opening the checkpoint");
}

} // namespace

int main() try {
    // A truncated Gaussian has the same subvoxel vertex on either flank.
    // Exercise all three storage strides and preserve the two other coordinates.
    for (int axis = 0; axis < 3; ++axis) {
        constexpr std::size_t width = 9, centre = 364;
        const long stride = axis == 0 ? 1 : axis == 1 ? 9 : 81;
        for (const int side : {-1, 1}) {
            std::vector<float> raw(width*width*width, 0);
            float n[3]{}, pos[3]{4,4,4};
            n[axis] = float(side);
            pos[axis] += .75f*float(side);
            for (int j = 0; j <= 3; ++j) {
                const float d = float(j)-.25f;
                raw[std::size_t(long(centre)+side*j*stride)] = std::exp(-d*d/5.12f);
            }
            op::refine_cut_peak(raw.data(), width, 3, centre, n, pos);
            for (int k = 0; k < 3; ++k)
                check(std::abs(pos[k] - (4.f+.25f*n[k])) < 1e-5f, "truncated ridge vertex");
            raw[std::size_t(long(centre)+side*stride)] = 0;
            pos[axis] = 4.125f;
            op::refine_cut_peak(raw.data(), width, 3, centre, n, pos);
            check(pos[axis] == 4.125f, "insufficient profile support");
            const auto next = std::size_t(long(centre)+side*stride);
            const auto last = std::size_t(long(centre)+side*2*stride);
            raw[centre] = 1;
            raw[next] = .5f;
            raw[last] = .4f;
            op::refine_cut_peak(raw.data(), width, 3, centre, n, pos);
            check(pos[axis] == 4.125f, "convex log profile");
            raw[last] = .2f;
            op::refine_cut_peak(raw.data(), width, 3, centre, n, pos);
            check(pos[axis] == 4.125f, "vertex outside the peak voxel");
            raw[centre] = 0;
            raw[next] = 1;
            raw[last] = .75f;
            raw[std::size_t(long(centre)+side*3*stride)] = .3f;
            op::refine_cut_peak(raw.data(), width, 4, centre, n, pos);
            check(pos[axis] == 4.125f, "raw peak belongs to the adjacent core");
        }
    }
    for (const auto* pin : {RETIRED_WINDING, RETIRED_SURFACE}) {
        check(::setenv("SPREZZATURA_NN_CHECKPOINT_SHA256", pin, 1) == 0, "cannot set digest");
        bool denied = false;
        try { authenticate_checkpoint(pin); }
        catch (const std::runtime_error& e) { denied = std::string(e.what()) == "retired checkpoint"; }
        check(denied, "an explicit digest must not authorize retired weights");
    }
    ::unsetenv("SPREZZATURA_NN_CHECKPOINT_SHA256");
    {
        bool denied = false;
        try { authenticate_checkpoint(QUAL_V2); }
        catch (const std::runtime_error& e) {
            denied = std::string(e.what()) == "checkpoint SHA-256 mismatch; refusing to load";
        }
        check(denied, "QUAL_V2 requires an explicit digest pin");
        const std::string wrong(64, '0');
        check(::setenv("SPREZZATURA_NN_CHECKPOINT_SHA256", wrong.c_str(), 1) == 0, "cannot set wrong digest");
        denied = false;
        try { authenticate_checkpoint(QUAL_V2); }
        catch (const std::runtime_error& e) {
            denied = std::string(e.what()) == "checkpoint SHA-256 mismatch; refusing to load";
        }
        check(denied, "QUAL_V2 rejects a mismatched digest pin");
        check(::setenv("SPREZZATURA_NN_CHECKPOINT_SHA256", QUAL_V2, 1) == 0, "cannot set QUAL_V2 digest");
        authenticate_checkpoint(QUAL_V2);
    }
    ::unsetenv("SPREZZATURA_NN_CHECKPOINT_SHA256");
    const auto dir = std::filesystem::temp_directory_path() / ("wf-nn-test-" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    const float values[6] = {1, 2, 3, 4, 5, 6};
    const Bytes storage(reinterpret_cast<const char*>(values), sizeof values);
    const auto file = dir / "tiny.pth";
    write(file, zip({{"tiny/data.pkl", pickle()}, {"tiny/data/0", storage}, {"tiny/version", "3\n"}}));

    const auto all = read_checkpoint(file, [](const std::string&) { return true; });
    check(all.sha256.size() == 64, "the reader reports the file digest");
    check(all.tensors.size() == 2, "the reader finds both tensors");
    const auto& a = all.tensors.at("model/a.weight");
    check(a.shape == std::vector<std::size_t>{2, 3} && a.data == std::vector<float>{1, 2, 3, 4, 5, 6},
          "a contiguous tensor keeps its values");
    const auto& b = all.tensors.at("model/b");
    check(b.shape == std::vector<std::size_t>{3, 2} && b.data == std::vector<float>{1, 4, 2, 5, 3, 6},
          "a strided tensor is gathered in C order");
    check(all.scalars.at("step") == "7" && all.scalars.at("name") == "tiny", "scalar leaves are text");
    check(!all.scalars.count("danger") && !all.tensors.count("danger"), "a pickled call stays opaque");

    const auto some = read_checkpoint(file, [](const std::string& name) { return name == "model/b"; });
    check(some.tensors.size() == 1 && some.tensors.count("model/b"), "the filter selects tensors");
    const auto fibre_pickle = [&](const std::vector<std::pair<std::string, std::vector<std::string>>>& groups) {
        Bytes p("\x80\x02}(", 4);
        for (const auto& [group, keys] : groups) {
            text(p, group);
            p += "}(";
            for (const auto& key : keys) {
                text(p, key);
                p += "ctorch._utils\n_rebuild_tensor_v2\n((";
                text(p, "storage");
                p += "ctorch\nFloatStorage\n";
                text(p, "0"); text(p, "cpu"); number(p, 6);
                p += "tQ";
                number(p, 0);
                p.push_back('('); number(p, 2); number(p, 3); p.push_back('t');
                p.push_back('('); number(p, 3); number(p, 1); p.push_back('t');
                p += "\x89" "ccollections\nOrderedDict\n)RtR";
            }
            p.push_back('u');
        }
        p += "u.";
        return p;
    };
    const auto pin_and_read = [&](const std::filesystem::path& path) {
        const auto header = read_checkpoint(path, [](const std::string&) { return false; });
        check(::setenv("SPREZZATURA_NN_CHECKPOINT_SHA256", header.sha256.c_str(), 1) == 0, "cannot pin fixture");
        return read_fibre_checkpoint(path.string());
    };
    const auto fibre_file = dir / "fibre_unet.pth";
    write(fibre_file, zip({{"tiny/data.pkl", fibre_pickle({{"fibre_unet", {"a.weight", "x.all_modules.0.weight"}}})},
                           {"tiny/data/0", storage}, {"tiny/version", "3\n"}}));
    {
        const auto loaded = pin_and_read(fibre_file);
        check(loaded.prefix == "fibre_unet/" && loaded.checkpoint.tensors.size() == 1 &&
              loaded.checkpoint.tensors.count("fibre_unet/a.weight"), "fibre_unet group accepted");
    }
    const auto qual_file = dir / "network_weights.pth";
    write(qual_file, zip({{"tiny/data.pkl", fibre_pickle({
                              {"network_weights", {"a.weight", "x.all_modules.0.weight"}},
                              {"auxiliary_weights", {"aux.weight"}}})},
                          {"tiny/data/0", storage}, {"tiny/version", "3\n"}}));
    {
        const auto loaded = pin_and_read(qual_file);
        check(loaded.prefix == "network_weights/" && loaded.checkpoint.tensors.size() == 1 &&
              loaded.checkpoint.tensors.count("network_weights/a.weight"), "network_weights group accepted");
    }
    const auto both_file = dir / "ambiguous_fibre.pth";
    write(both_file, zip({{"tiny/data.pkl", fibre_pickle({{"fibre_unet", {"a.weight"}},
                                                           {"network_weights", {"b.weight"}}})},
                          {"tiny/data/0", storage}, {"tiny/version", "3\n"}}));
    {
        bool denied = false;
        try { (void)pin_and_read(both_file); }
        catch (const std::runtime_error& e) {
            denied = std::string(e.what()).find("ambiguous fibre checkpoint") != std::string::npos;
        }
        check(denied, "ambiguous fibre checkpoint rejected");
    }
    {
        bool denied = false;
        try { (void)pin_and_read(file); }
        catch (const std::runtime_error& e) {
            denied = std::string(e.what()) == "expected explicit fibre_unet or network_weights tensors";
        }
        check(denied, "missing fibre tensor group rejected");
    }
    ::unsetenv("SPREZZATURA_NN_CHECKPOINT_SHA256");
    bool changed = false;
    try {
        read_checkpoint(file, [](const std::string&) { return true; }, [&](const Checkpoint& header) {
            check(header.sha256 == all.sha256, "unexpected checkpoint before mutation");
            auto modified = storage;
            modified[0] ^= 1;
            write(file, zip({{"tiny/data.pkl", pickle()}, {"tiny/data/0", modified}, {"tiny/version", "3\n"}}));
        });
    } catch (const std::runtime_error& error) {
        changed = std::string(error.what()).find("changed after authentication") != std::string::npos;
    }
    check(changed, "a concurrent tensor mutation must fail before decoding");
    write(file, zip({{"tiny/data.pkl", pickle()}, {"tiny/data/0", storage}, {"tiny/version", "3\n"}}));

    write(dir / "deflated.pth", zip({{"tiny/data.pkl", pickle()}, {"tiny/data/0", storage}}, 8));
    check(refused(dir / "deflated.pth"), "a compressed archive is refused");
    write(dir / "short.pth", zip({{"tiny/data.pkl", pickle()}, {"tiny/data/0", storage.substr(0, 20)}}));
    check(refused(dir / "short.pth"), "a storage shorter than its tensor is refused");
    write(dir / "none.pth", "not a checkpoint");
    check(refused(dir / "none.pth"), "a file that is no archive is refused");

    Npz npz;
    const double grad[2] = {.5, -1.5};
    npz.add("phase", "<f4", {2, 3}, values, sizeof values);
    npz.add("grad_phi_xyz", "<f8", {2}, grad, sizeof grad);
    const auto bytes = npz.finish();
    const Bytes archive(bytes.begin(), bytes.end());
    check(archive.rfind("PK\x03\x04", 0) == 0 && archive.find("phase.npy") != Bytes::npos &&
          archive.find("grad_phi_xyz.npy") != Bytes::npos, "the archive names its arrays");
    const auto header = archive.find("\x93NUMPY");
    check(header != Bytes::npos && archive[header+6] == 1 && archive[header+7] == 0, "arrays use NPY version 1.0");
    check(archive.find("'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }") != Bytes::npos,
          "the header states type, order and shape");
    const auto data = archive.find('\n', header) + 1;
    check((data - header) % 64 == 0 && std::memcmp(archive.data()+data, values, sizeof values) == 0,
          "the data follows an aligned header");

    // The centre of an anisotropic ridge is either on one voxel or halfway
    // between two neighbours. Only the second case has a near tie.
    {
        auto backend = make_cpu_backend("fp32", "first");
        const auto margin = [&](float centre, bool mixed_normals = false) {
            constexpr std::size_t side = 32;
            std::vector<float> maps(2*side*side*side);
            for (std::size_t z = 0; z < side; ++z)
                for (std::size_t y = 0; y < side; ++y)
                    for (std::size_t x = 0; x < side; ++x) {
                        // A second ridge can have a weak normal. The strong one
                        // supplies the width reference for the fused-fibre check.
                        const float u = float(y)-centre, v = float(z)-(mixed_normals ? 10.f : 16.f);
                        const float w = float(z)-21.f;
                        const float main_peak = std::exp(-u*u/32-v*v/2);
                        maps[(z*side+y)*side+x] = mixed_normals ?
                            std::max(main_peak, std::exp(-u*u/4-w*w/2)) : main_peak;
                    }
            auto input = backend->upload({1, 2, side, side, side}, maps.data());
            RidgeMeasure options;
            const auto baseline = backend->ridge_nodes(input, 0, 8, options);
            double risk = -1;
            options.margin_risk = &risk;
            const auto measured = backend->ridge_nodes(input, 0, 8, options);
            check(!baseline[0].empty() && measured[1].empty(), "ridge test needs a nonempty family");
            check(baseline[0].size() == measured[0].size() &&
                  std::memcmp(baseline[0].data(), measured[0].data(), baseline[0].size()*sizeof(baseline[0][0])) == 0,
                  "measuring the margin preserves every node");
            if (mixed_normals) {
                // The same peak exposure is divided by the final retained count.
                options.weak_normal = false;
                double strong_only_risk = -1;
                options.margin_risk = &strong_only_risk;
                const auto strong_only = backend->ridge_nodes(input, 0, 8, options);
                check(measured[0].size() == 32 && strong_only[0].size() == 16 && strong_only[1].empty(),
                      "weak-normal filtering must retain the strong ridge");
                check(risk > 0 && strong_only_risk > risk && strong_only_risk <= 1,
                      "the margin denominator must include retained weak nodes");
            }
            return risk;
        };
        (void)margin(15.5001f, true);
        const double sharp = margin(16.f), ambiguous = margin(15.5001f);
        check(sharp >= 0 && sharp < ambiguous && ambiguous <= 1, "narrower peak margins raise the risk");
    }

    {
        // A 512^3 cube with 257 zeros, one 254 and all other samples 255.
        constexpr double n = 512*512*512-257;
        const double partial[]{n, 255*n-1, 65025*n-509};
        double stats[2]{};
        op::NonzeroStats{partial, 1, stats}(0);
        check(std::abs((254-stats[0])*stats[1]+std::sqrt(n-1)) < 1e-6, "almost constant CT");
    }
    // DINOvol's FP32 Compass table for 24 rotary pairs, compared with the legacy FP64 transform.
    check(std::abs(Backbone::hartley(24, 5, 7, true)+0.1443374752998352) < 1e-7 &&
          std::abs(Backbone::hartley(24, 7, 5, true)+0.1443377137184143) < 1e-7, "v3 Hartley rounding order");
    check(std::abs(Backbone::hartley(24, 22, 21, false)-1/std::sqrt(24.)) < 1e-13, "legacy Hartley precision");
    // Operations of the surface model against values worked out by hand, in both storage types.
    for (const char* precision : {"fp32", "bf16"}) {
        const auto backend = make_cpu_backend(precision, "last");
        auto& b = *backend;
        const std::uint8_t ct[]{0, 1, 2, 0, 0, 0, 0, 0, 7, 0, 7, 7, 255, 254, 0, 0};
        auto input = b.bytes({4, 1, 1, 1, 4}, ct);
        b.zscore_nonzero(input);
        check(b.download(input) == std::vector<float>{0, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, -1, 0, 0},
              "nonzero population deviation per cube, including empty, constant and padded CT");
        const auto near = [](float a, float e, float limit = 1e-5f) { return std::fabs(a-e) <= limit; };
        // Orientation tensor of a known normal (z, y, x): Q = n n^T - I/3, packed zz, yy, zy, zx, yx.
        const float nz = 2.f/3, ny = -1.f/3, nx = 2.f/3;
        const float q[10]{nz*nz-1.f/3, 0, ny*ny-1.f/3, 0, nz*ny, 0, nz*nx, 0, ny*nx, 0};
        const auto axis = b.download(b.orientation_normal(b.exact({1, 5, 1, 1, 2}, q)));
        const float sign = axis[0] > 0 ? 1.f : -1.f;
        check(near(axis[0], sign*nx) && near(axis[2], sign*ny) && near(axis[4], sign*nz),
              "the normal is the main axis of the orientation tensor in X, Y, Z order");
        check(axis[1] == 0 && axis[3] == 0 && axis[5] == 1, "an empty orientation tensor gives the Z axis");
        // Projection, means and shift.
        const float x[8]{1, 2, 3, 4, 10, 20, 30, 40};
        auto t = b.upload({1, 2, 1, 2, 2}, x);
        const auto y = b.download(b.project(t, b.floats({1, .5f, -1, 0}), b.floats({.25f, 0})));
        check(near(y[0], 6.25f) && near(y[3], 24.25f) && near(y[4], -1) && near(y[7], -4),
              "a projection is a linear map over the channels");
        const auto means = b.means(t);
        check(means.size() == 2 && near(means[0], 2.5f) && near(means[1], 25), "means are per sample and channel");
        b.shift(t, {2.5f, 25});
        const auto centred = b.download(t);
        check(near(centred[0], -1.5f) && near(centred[7], 15), "a shift subtracts one value per channel");
        // Adaptive average bins: three cells over four voxels overlap.
        const float line[4]{0, 4, 8, 16};
        const auto pooled = b.area_pool(b.upload({1, 1, 1, 1, 4}, line), {1, 1, 3});
        check(near(pooled[0], 2) && near(pooled[1], 6) && near(pooled[2], 12), "area pooling uses adaptive bins");
        // Sheets with a band probability of one weigh 1/4; the others do not count.
        const float band[4]{40, 40, -40, 0}, phase[4]{.25f, .25f, .7f, .1f};
        const auto sums = b.phase_sums(b.exact({1, 1, 1, 1, 4}, phase), b.exact({1, 1, 1, 1, 4}, band));
        check(std::fabs(sums[0][0]-.5) < 1e-6 && std::fabs(sums[0][1]) < 1e-6 && std::fabs(sums[0][2]-.5) < 1e-6,
              "phase sums weigh the sheets");
        // Phasors of a cube of side two on one cell: constant cues against a base phase of 1/4 turn.
        const float ones[8]{1, 1, 1, 1, 1, 1, 1, 1}, quarter[8]{.25f, .25f, .25f, .25f, .25f, .25f, .25f, .25f};
        const float logits[8]{40, 40, 40, 40, 40, 40, 40, 40}, raw[8]{0, 0, 0, 0, 7, 7, 7, 7};
        const auto cube = b.upload({1, 1, 2, 2, 2}, ones);
        const auto phasor = b.phasor_pool(cube, cube, b.upload({1, 1, 2, 2, 2}, raw), b.exact({1, 1, 2, 2, 2}, quarter),
                                          b.exact({1, 1, 2, 2, 2}, logits), 1);
        check(phasor.size() == 15 && near(phasor[1], 0) && near(phasor[4], .25f) && near(phasor[5], 1) &&
              near(phasor[8], .25f) && near(phasor[11], 1) && near(phasor[12], .5f) && near(phasor[13], 0) &&
              near(phasor[14], 1), "pooled phasors hold the real part, the imaginary part and the means");
    }

    verify_identity();
    std::filesystem::remove_all(dir);
    std::cout << "nn: PASS\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "nn: FAIL " << error.what() << '\n';
    return 1;
}
