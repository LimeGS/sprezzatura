// Checkpoint reader and NPZ writer of the native model worker.
#include "npz.hpp"
#include "pth.hpp"

#include <cstring>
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

} // namespace

int main() try {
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

    std::filesystem::remove_all(dir);
    std::cout << "nn: PASS\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "nn: FAIL " << error.what() << '\n';
    return 1;
}
