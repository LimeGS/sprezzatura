// Offline CPU inference, disk solve and TIFXYZ checks against independent synthetic references.
#include "inference_fixtures.hpp"
#include "wf/json.hpp"

#include <array>
#include <iostream>
#include <map>
#include <set>

namespace inference {
using wf::flow::Json;
using wf::flow::parse_json;
using wf::flow::read_json;

void check_config(const Path& worker, const Path& quant) {
    int index = 0;
    for (const auto& norm : {text("zscore_nonzero"), text("unknown"), "N"s}) {
        const auto file = "norm-" + std::to_string(index++) + ".pt";
        winding_checkpoint(file, Model::surface, {}, text("0.25"), norm);
        run({worker, "surface-maps", "cpu", file, "32"}, digest(file), {}, 30, "ct_norm");
    }
    const std::vector<std::pair<Bytes, bool>> configs{
        {"N", false}, {"}", false}, {"]", false}, {"", true}, {real(8.0000004), false},
        {real(INFINITY), false}, {real(NAN), false}, {text("1bad"), false}, {real(0.0000004), true}, {real(8), true}};
    index = 0;
    for (const auto& [turns, valid] : configs) {
        const auto file = "turns-" + std::to_string(index++) + ".pt";
        winding_checkpoint(file, Model::surface, {}, turns);
        const Bytes input(32*32*32, '\0');
        const auto error = valid ? "" : "invalid phasor record";
        run({worker, "surface-maps", "cpu", file, "32"}, digest(file), input, 30, error);
        if (fs::exists(quant) && !valid)
            run({quant, "cpu", "winding", file, "32", "bf16"}, digest(file), input, 30, error);
    }
}

// Rotate pairs of rows and planes differently to expose transposes while preserving pooling.
Bytes volume(const Bytes& line, int step, int side) {
    Bytes data;
    for (int z = 0; z < side; z += step) for (int y = 0; y < side; y += step) {
        const int offset = (2*(y/2) + 6*(z/2)) % 8 / step;
        const auto rotated = line.substr(offset) + line.substr(0, offset);
        for (int x = 0; x < side; x += 8) data += rotated;
    }
    return data;
}

int delta(std::string_view a, std::string_view b) {
    require(a.size() == b.size(), "stream length mismatch");
    int error = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        error = std::max(error, std::abs(int(uint8_t(a[i])) - int(uint8_t(b[i]))));
    return error;
}

// SDK-072: scalar reference for both outputs of the two-level encoder skip.
Bytes reference(const Bytes& pattern) {
    std::array<double, 8> row{};
    for (int i = 0; i < 8; ++i) row[i] = uint8_t(pattern[i]);
    for (int i = 0; i < 3; ++i) {
        const double mean = std::accumulate(row.begin(), row.end(), 0.) / 8;
        double var = 0;
        for (auto v : row) var += (v-mean)*(v-mean);
        const double scale = i ? std::sqrt(var/8 + 1e-5) : std::max(10., std::sqrt(var/8));
        for (auto& v : row) {
            v = (v-mean) / scale;
            if (i && v < 0) v *= std::pow(.01, 3-i);
        }
    }
    Bytes result;
    for (int step : {1, 2}) {
        const int side = 32 / step;
        Bytes first;
        for (int family : {1, 2}) {
            Bytes line;
            for (int j = 0; j < 8; j += step) {
                double p = 0;
                for (int k = j; k < j+step; ++k) {
                    const double v = row[k];
                    const std::array<double, 4> logits{std::exp(5.), std::exp(2*v), std::exp(4-v), 1};
                    p += logits[family] / std::accumulate(logits.begin(), logits.end(), 0.);
                }
                line += char(std::lrint(255*p/step));
            }
            auto channel = volume(line, step, 32);
            if (family == 1) first = channel;
            else require(delta(first, channel) > 2, "family swap");
            auto [lo, hi] = std::minmax_element(channel.begin(), channel.end(),
                [](uint8_t a, uint8_t b) { return a < b; });
            require(uint8_t(*hi) - uint8_t(*lo) > 2, "constant family");
            Bytes transposed;
            for (int z = 0; z < side; ++z) for (int y = 0; y < side; ++y)
                transposed.append(channel, (y*side + z)*side, side);
            require(delta(channel, transposed) > 2, "Y/Z transpose");
            result += channel;
        }
    }
    return result;
}

void check_stream(const Path& worker) {
    fs::create_directory("stream-check");
    const auto stage = fs::absolute("stream-check"), invalid = fs::absolute("invalid.pt");
    auto stream = [&](const Path& file) -> Args {
        return {worker, "fibre-unet", "cpu", file, stage, "--stream", "64", "16", "2", "fp32", "eager", "both"};
    };
    auto unbound = stream(fs::absolute("both.pt"));
    unbound.push_back(std::string(64, '0'));
    run(unbound, digest("both.pt"), {}, 15, "Qual precision profile changed", stage);
    for (bool tampered : {false, true}) {
        if (tampered) write_file(invalid, "invalid zip");
        for (bool fibre : {true, false}) {
            auto args = fibre ? stream(invalid) : Args{worker, "surface-maps", "cpu", invalid, "32"};
            const auto out = run(args, digest(fibre ? "both.pt" : "surface.pt"), {}, 15,
                                 tampered ? "SHA-256 mismatch" : "cannot open the file", stage);
            require(out.empty() && fs::is_empty(stage) && fs::exists(invalid) == tampered,
                    "unexpected output on checkpoint rejection");
        }
    }
    std::array<Bytes, 3> patterns{Bytes(8, 0), Bytes(8, 0), Bytes(8, 0)};
    patterns[0][0] = 2;
    patterns[1][3] = 40;
    patterns[2][6] = char(210);
    std::vector<Bytes> expected;
    for (const auto& pattern : patterns) {
        auto maps = reference(pattern);
        for (const auto& previous : expected) {
            int offset = 0;
            for (int n : {32768, 32768, 4096, 4096}) {
                require(delta(maps.substr(offset, n), previous.substr(offset, n)) > 2, "indistinguishable windows");
                offset += n;
            }
        }
        expected.push_back(std::move(maps));
    }
    int pair[2];
    require(!::socketpair(AF_UNIX, SOCK_STREAM, 0, pair), "stream socketpair");
    const int host = pair[0];
    const timeval limit{30, 0};
    for (auto mode : {SO_RCVTIMEO, SO_SNDTIMEO})
        require(!::setsockopt(host, SOL_SOCKET, mode, &limit, sizeof limit), "stream timeout");
    Child process(stream(fs::absolute("both.pt")), digest("both.pt"), ".", pair[1], host);
    ::close(pair[1]);
    auto receive = [&](std::size_t n) {
        Bytes data(n, '\0');
        if (::recv(host, data.data(), n, MSG_WAITALL) != ssize_t(n))
            throw std::runtime_error("short stream reply: " + read_file("stderr"));
        return data;
    };
    require(receive(1) == "R", "stream startup");
    for (int start : {0, 2}) {
        const auto count = start ? 1 : 2;
        Bytes data = 'B' + pack(uint32_t(count));
        for (int j = start; j < start + count; ++j) data += volume(patterns[j], 1, 64);
        for (std::size_t pos = 0; pos < data.size();) {
            const auto sent = ::send(host, data.data() + pos, data.size() - pos, MSG_NOSIGNAL);
            require(sent > 0, "cannot send stream batch");
            pos += std::size_t(sent);
        }
        require(receive(1) == "Y", "batch reply");
        for (int j = start; j < start + count; ++j)
            require(delta(receive(expected[j].size()), expected[j]) <= 1, "stream window " + std::to_string(j));
    }
    require(!::shutdown(host, SHUT_WR), "stream shutdown");
    process.finish(15);
    ::close(host);

    // Qual V2 checkpoints store weights under network_weights/ and still require an explicit pin.
    const auto qual_stage = fs::absolute("qual-stream-check");
    fs::create_directory(qual_stage);
    auto qual_stream = [&](const Path& file) -> Args {
        return {worker, "fibre-unet", "cpu", file, qual_stage, "--stream", "64", "16", "2", "fp32", "eager", "both"};
    };
    const auto qual_path = fs::absolute("both-qual.pt");
    fibre_checkpoint(qual_path, true, "network_weights");
    const auto qual_out = run(qual_stream(qual_path), {}, {}, 15, "SHA-256 mismatch", qual_stage);
    require(qual_out.empty() && fs::is_empty(qual_stage), "unexpected output on unpinned network_weights checkpoint");
    const auto ambiguous_path = fs::absolute("ambiguous-fibre.pt");
    {
        // Write both fibre_unet/ and network_weights/ groups into one archive.
        Members members;
        Bytes pkl = "\x80\x02}(";
        auto integer = [](int value) { return 'J' + pack(int32_t(value)); };
        for (std::size_t idx = 0; idx < 2; ++idx) {
            const std::string group = idx ? "network_weights" : "fibre_unet";
            const auto id = std::to_string(idx);
            pkl += text(group) + "}(" + text("a.weight") +
                   "ctorch._utils\n_rebuild_tensor_v2\n((" + text("storage") +
                   "ctorch\nFloatStorage\n" + text(id) + text("cpu") + integer(1) +
                   "tQ" + integer(0) + "(" + integer(1) + "t(" + integer(1) + "t\x89"
                   "ccollections\nOrderedDict\n)RtRu";
            const float one = 1.0f;
            members.emplace_back("tiny/data/" + id, Bytes(reinterpret_cast<const char*>(&one), sizeof(float)));
        }
        members.emplace_back("tiny/data.pkl", pkl + "u.");
        members.emplace_back("tiny/version", "3\n");
        write_file(ambiguous_path, zip(members, true));
    }
    const auto amb_out = run(qual_stream(ambiguous_path), digest(ambiguous_path), {}, 15,
                             "ambiguous fibre checkpoint", qual_stage);
    require(amb_out.empty() && fs::is_empty(qual_stage), "unexpected output on ambiguous fibre checkpoint");
    {
        int qpair[2];
        require(!::socketpair(AF_UNIX, SOCK_STREAM, 0, qpair), "qual stream socketpair");
        const int qhost = qpair[0];
        for (auto mode : {SO_RCVTIMEO, SO_SNDTIMEO})
            require(!::setsockopt(qhost, SOL_SOCKET, mode, &limit, sizeof limit), "qual stream timeout");
        Child qprocess(qual_stream(qual_path), digest(qual_path), ".", qpair[1], qhost);
        ::close(qpair[1]);
        auto qreceive = [&](std::size_t n) {
            Bytes data(n, '\0');
            if (::recv(qhost, data.data(), n, MSG_WAITALL) != ssize_t(n))
                throw std::runtime_error("short qual stream reply: " + read_file("stderr"));
            return data;
        };
        require(qreceive(1) == "R", "qual stream startup");
        Bytes data = 'B' + pack(uint32_t(1)) + volume(patterns[0], 1, 64);
        for (std::size_t pos = 0; pos < data.size();) {
            const auto sent = ::send(qhost, data.data() + pos, data.size() - pos, MSG_NOSIGNAL);
            require(sent > 0, "cannot send qual stream batch");
            pos += std::size_t(sent);
        }
        require(qreceive(1) == "Y", "qual batch reply");
        require(delta(qreceive(expected[0].size()), expected[0]) <= 1, "qual stream window 0");
        require(!::shutdown(qhost, SHUT_WR), "qual stream shutdown");
        qprocess.finish(15);
        ::close(qhost);
    }
}

// SDK-082: distance to the nearest periodic lane and layer, including the reflected contact.
void crossed_layers(const Path& worker, bool contact, bool mirror = false) {
    Bytes raw;
    for (int family : {0, 1}) for (int plane = 0; plane < 96; ++plane) {
        const int z = mirror ? 95 - plane : plane;
        const double depth = std::remainder(z - 8*family, 16.);
        for (int y = 0; y < 96; ++y) for (int x = 0; x < 96; ++x) {
            const double lane = std::remainder((family ? y : x) - 8, 12.);
            double dz = depth;
            if (contact && x > 60 && std::abs(z - 49.5) < 6)
                dz = family ? INFINITY : std::min(std::abs(z-48), std::abs(z-51));
            raw += pack(float(.9 * std::exp(-lane*lane/8 - dz*dz/5.12)));
        }
    }
    const Bytes data = run({worker, "ridge", "cpu", "96", "16"}, {}, raw, 60);
    std::size_t offset = 0;
    for (int family : {0, 1}) {
        const auto count = sample<uint32_t>(data, offset);
        offset += 4;
        require(count > 1000, "too few ridge nodes");
        std::set<std::pair<int, int>> boundary, expected;
        for (uint32_t i = 0; i < count; ++i) {
            const auto node = sample<std::array<float, 10>>(data, offset);
            offset += 40;
            for (float v : node) require(std::isfinite(v), "nonfinite ridge node");
            for (int j = 0; j < 3; ++j) require(node[j] > 15 && node[j] < 80, "ridge outside core");
            const double x = node[0], z = mirror ? 95. - node[2] : node[2];
            if (contact) {
                require(x <= 60 || std::abs(z - 49.5) >= 6, "ridge in contact zone");
                if (family && std::lrint(x) >= 60 && std::abs(z - 56) < .2)
                    boundary.emplace(std::lrint(x), std::lrint(node[1]));
            }
            require(std::abs(std::remainder(node[family] - 8., 12.)) < .2 &&
                    std::abs(std::remainder(z - 8*family, 16.)) < .2, "ridge off center");
            require(std::abs(node[4-family]) > .98 && std::abs(node[8]) > .95, "ridge direction or normal");
        }
        if (contact && family) {
            for (int x = 60; x < 80; ++x) for (int y = 20; y < 80; y += 12) expected.emplace(x, y);
            require(boundary == expected, "incomplete ridge contact boundary");
        }
    }
    require(offset == data.size(), "trailing ridge data");
}

std::size_t check_pairs() {
    const auto fibres = read_json("fibres/fibres.json");
    const auto& summary = fibres.at("pairs");
    const auto& counts = summary.at("counts").array();
    require(fibres.at("status").str() == "TRACED" && fibres.at("worker_exit").str() == "clean" &&
            fibres.at("checkpoint_sha256").str() == digest("qual.pt") &&
            fibres.at("windows").at("predicted").integer() == 1 && counts.size() == 1 &&
            summary.at("lags_um").array().size() == 1 && summary.at("lags_um").array()[0].number() == 32,
            fibres.dump());
    const auto count = counts[0].size_value();
    const auto curves = read_file("fibres/fibres.bin"), pairs = read_file("fibres/pairs.bin");
    require(curves.starts_with("SPZFIBR1") && pairs.starts_with("SPZPAIR1") &&
            count && (pairs.size()-8) % 32 == 0 && (pairs.size()-8)/32 == count, "fibre record lengths");
    // Stop at the first measured point reaching a 32 um arc on the isotropic 8 um grid.
    using Point = std::array<float, 3>;
    std::size_t row = 8;
    for (std::size_t offset = 8; offset < curves.size();) {
        const auto family = sample<uint8_t>(curves, offset);
        const auto size = sample<uint32_t>(curves, offset+1);
        offset += 5;
        require(family <= 1 && size >= 2, "invalid fibre curve");
        auto start = sample<Point>(curves, offset), previous = start;
        offset += 12;
        double arc = 0;
        for (uint32_t i = 1; i < size; ++i) {
            const auto next = sample<Point>(curves, offset);
            offset += 12;
            arc += 8 * std::hypot(double(next[0])-previous[0], double(next[1])-previous[1], double(next[2])-previous[2]);
            previous = next;
            if (arc < 32) continue;
            const auto weight = sample<float>(pairs, row+24);
            require(sample<Point>(pairs, row) == start && sample<Point>(pairs, row+12) == next &&
                    std::lrint(start[0]) == 23 && std::lrint(next[0]) == 23 &&
                    std::abs(start[1]-16.) <= 4 && std::abs(next[1]-16.) <= 4 &&
                    weight > 0 && weight <= 1 && sample<uint32_t>(pairs, row+28) == family, "wrong ridge pair");
            row += 32;
            start = next;
            arc = 0;
        }
    }
    require(row == pairs.size(), "wrong ridge pair count");
    return count;
}

std::size_t npy_offset(const Bytes& data) {
    require(data.starts_with("\x93NUMPY\x01\x00"s), "expected NPY v1");
    const std::size_t offset = 10 + sample<uint16_t>(data, 8);
    require(offset <= data.size(), "truncated NPY header");
    return offset;
}

std::size_t check_layout(const Bytes& data, const std::string& dtype, const std::string& shape,
                         const std::string& name) {
    const auto offset = npy_offset(data);
    const auto header = data.substr(10, offset-10);
    const auto layout = "{'descr': '" + dtype + "', 'fortran_order': False, 'shape': (" + shape + "), }";
    require(header.starts_with(layout) && header.ends_with('\n') &&
            header.find_first_not_of(' ', layout.size()) == header.size()-1, "unexpected NPY layout: " + name);
    return offset;
}

Members check_surface(const Path& dir, const Json& tile) {
    const auto file = dir/tile.at("path").str();
    require(digest(file) == tile.at("sha256").str(), "tile SHA-256");
    const auto archive = read_file(file);
    Members members;
    for (std::size_t pos = 0; sample<uint32_t>(archive, pos) == 0x04034b50;) {
        const auto size = sample<uint32_t>(archive, pos+18);
        const auto length = sample<uint16_t>(archive, pos+26);
        auto name = archive.substr(pos+30, length);
        pos += 30 + length;
        members.emplace_back(name, archive.substr(pos, size));
        pos += size;
    }
    // Rebuild the directory and all CRCs independently of the worker.
    require(zip(members, false) == archive, "invalid surface archive");
    require(members.size() == 5, "unexpected surface member count");
    auto verify = [&]<class T>(const std::string& name, std::initializer_list<T> values) {
        unsigned matches = 0;
        for (const auto& [key, data] : members) if (key == name) {
            ++matches;
            auto pos = check_layout(data, sizeof(T) == 4 ? "<f4" : "<f8",
                                    values.size() == 3 ? "16, 16, 16, 3" : "16, 16, 16", name);
            require(pos % 64 == 0, "unaligned NPY member: " + name);
            for (int i = 0; i < 4096; ++i) {
                for (T expected : values) {
                    if (name == "feather.npy") {
                        // Window centers are half a voxel from the edge, sampled every two voxels.
                        auto taper = [](int k) { return std::min({1., (2*k+.5)/8, (31.5-2*k)/8}); };
                        expected = T(taper(i/256) * taper(i/16%16) * taper(i%16));
                    }
                    require(sample<T>(data, pos) == expected, name + " at node " + std::to_string(i));
                    pos += sizeof(T);
                }
            }
            require(pos == data.size(), "trailing data in " + name);
        }
        require(matches == 1, "missing or duplicate " + name);
    };
    verify("surface_prob.npy", {.5f});
    verify("normal_xyz.npy", {1.f, 0.f, 0.f});
    verify("phase.npy", {.25f});
    verify("grad_phi_xyz.npy", {0., 0., 0.});
    verify("feather.npy", {1.f});
    return members;
}

void check_surface_mutations(const Members& original, const Json& tile) {
    auto reject = [&](Members members, const std::string& expected) {
        const Path path = "mutated.npz";
        write_file(path, zip(members, false));
        auto receipt = tile.object();
        receipt["path"] = Json(path.string());
        receipt["sha256"] = Json(digest(path));
        try {
            check_surface(".", Json(receipt));
        } catch (const std::runtime_error& e) {
            if (e.what() == expected) return;
            throw;
        }
        throw std::runtime_error("accepted mutated surface tile: " + expected);
    };
    for (auto [name, from, to] : {std::array<std::string, 3>{"surface_prob.npy", "<f4", "<i4"},
                                 {"normal_xyz.npy", "16, 16, 16, 3", "3, 16, 16, 16"},
                                 {"grad_phi_xyz.npy", "False", "True "}}) {
        auto members = original;
        for (auto& [key, data] : members)
            if (key == name) data.replace(data.find(from), from.size(), to);
        reject(members, "unexpected NPY layout: " + name);
    }
    // SDK-113: keep the payload intact and rebuild the ZIP and receipt after removing one padding byte.
    for (std::size_t i = 0; i < original.size(); ++i) {
        auto members = original;
        auto& [name, data] = members[i];
        const auto padding = npy_offset(data) - 2;
        require(data.at(padding) == ' ', "expected NPY padding: " + name);
        data.erase(padding, 1);
        data.replace(8, 2, pack(uint16_t(sample<uint16_t>(data, 8) - 1)));
        reject(members, "unaligned NPY member: " + name);
    }
    auto extra = original;
    extra.emplace_back("embedding.npy", original.front().second);
    reject(extra, "unexpected surface member count");
}

std::vector<double> field_values(const Path& root, const Json& receipt, const Json& volume) {
    const auto path = root / "solve" / receipt.at("field").str();
    require(digest(path) == volume.at("field_sha256").str(), "field digest");
    const auto data = read_file(path);
    const auto pos = check_layout(data, "<f8", "16, 16, 16, ", "field");
    require(data.size() == pos + 4096*8, "unexpected field length");
    std::vector<double> values(4096);
    std::memcpy(values.data(), data.data()+pos, values.size()*8);
    for (double v : values) require(std::isfinite(v), "nonfinite field");
    return values;
}

// Read the single deflated TIFF tile directly, independently of verify-tifxyz.
template<class T = float>
std::vector<T> pixels(const Path& path, const Json& shape) {
    const auto raw = read_file(path);
    require(raw.starts_with("II*\0"s), path.string());
    const std::size_t offset = sample<uint32_t>(raw, 4);
    const auto count = sample<uint16_t>(raw, offset);
    std::map<uint16_t, uint32_t> tags;
    for (int i = 0; i < count; ++i) {
        auto p = offset + 2 + 12*i;
        tags[sample<uint16_t>(raw, p)] = sample<uint32_t>(raw, p+8);
    }
    const std::size_t w = tags.at(256), h = tags.at(257), stride = tags.at(322), rows = tags.at(323);
    require(shape.array().size() == 2 && h == shape.array()[0].size_value() && w == shape.array()[1].size_value() &&
            w && w <= stride && h && h <= rows && stride <= 4096 && rows <= 4096 &&
            tags.at(259) == 8 && tags.at(258) == 8*sizeof(T), path.string());
    const auto start = tags.at(324), size = tags.at(325);
    require(start <= raw.size() && size <= raw.size()-start, "truncated TIFF");
    std::vector<T> tile(stride*rows), result;
    uLongf bytes = tile.size()*sizeof(T);
    require(uncompress(reinterpret_cast<Bytef*>(tile.data()), &bytes,
                       reinterpret_cast<const Bytef*>(raw.data()+start), size) == Z_OK &&
            bytes == tile.size()*sizeof(T), "invalid TIFF tile");
    for (std::size_t y = 0; y < h; ++y)
        result.insert(result.end(), tile.begin()+y*stride, tile.begin()+y*stride+w);
    return result;
}

using Center = std::map<std::size_t, std::array<double, 2>>;

Center check_render(const Path& dir, const Json& meta) {
    const auto& shape = meta.at("shape_yx");
    const auto mask = pixels<uint8_t>(dir/"mask.tif", shape);
    const auto x = pixels(dir/"x.tif", shape), z = pixels(dir/"z.tif", shape);
    const auto nx = pixels(dir/"normal-x.tif", shape), nz = pixels(dir/"normal-z.tif", shape);
    Center center;
    const auto& counts = meta.at("ct_pixels").array();
    const auto& depths = meta.at("depth_offsets_um").array();
    require(counts.size() == 3 && depths.size() == 3 && !meta.at("physical_acceptance").boolean(), meta.dump());
    for (int j = 0; j < 3; ++j) {
        const double depth = j-1;
        const auto name = "layers/000" + std::to_string(j);
        const auto layer = pixels(dir/(name + ".tif"), shape);
        const auto valid = pixels<uint8_t>(dir/(name + "-mask.tif"), shape);
        std::size_t kept = 0;
        for (std::size_t i = 0; i < mask.size(); ++i) if (mask[i]) {
            ++kept;
            const double u = x[i] + depth*nx[i], v = z[i] + depth*nz[i];
            require(valid[i] && std::isfinite(x[i]) && std::isfinite(layer[i]) &&
                    u >= 0 && u < 22 && v >= 0 && v <= 31 &&
                    std::abs(layer[i] - (10 + 3*u + v)) <= 0x1p-17, name + " pixel " + std::to_string(i));
            if (depth == 0) center[i] = {x[i], layer[i]};
        }
        require(kept && kept == meta.at("geometry_pixels").size_value() &&
                counts[j].size_value() == kept && depths[j].number() == depth*8, meta.dump());
    }
    return center;
}

void exercise(const Path& binary, const Path& provider) {
    const auto worker = provider.empty() ? binary.parent_path()/"sprezzatura-nn" : provider;
    const auto quant = worker.parent_path()/"sprezzatura-nn-quant";
    auto cli = [&](Args args, const std::string& model = {}, const std::string& rejection = {}) {
        args.insert(args.begin(), binary);
        if (!model.empty()) {
            args.insert(args.end(), {"--device", "cpu", "--checkpoint", model});
            if (!provider.empty()) args.insert(args.end(), {"--provider", provider.string()});
        }
        const auto out = run(args, model.empty() ? "" : digest(model), {}, 120, rejection);
        return rejection.empty() ? parse_json(out) : Json();
    };
    synthetic_ct();
    fibre_checkpoint("qual.pt");
    fibre_checkpoint("both.pt", true);
    winding_checkpoint("surface.pt");
    check_config(worker, quant);
    check_stream(worker);
    crossed_layers(worker, false);
    crossed_layers(worker, true);
    write_file("fibres.json", R"({
        "schema":"sprezzatura-fibres-v1","ct":"ct.npy","spacing_xyz":[8,8,8],
        "window":64,"border":16,"batch":1,"readers":1,"tracers":1,
        "precision":"fp32","pair_lags_um":[32]})");
    const auto traced = cli({"fibres", "--config", "fibres.json", "--output", "fibres"}, "qual.pt");
    require(traced.at("requested_engine").str() == "eager" && traced.at("effective_engine").str() == "native",
            traced.dump());
    const auto count = check_pairs();

    for (Path dir : {"plan", "v2", "bad"}) {
        fs::create_directories(dir/"winding-surface");
        write_file(dir/"winding-surface/PLAN.json", R"({
            "schema":"winding-surface-scroll-v1","recipe":"atlas-winding-scroll-reduced-v1",
            "ratio":2,"batch":1,"voxel_spacing_um":8,"origin_xyz":[0,0,0],"frame":"synthetic/ramp",
            "windows":[{"id":"w0000_0000_0000","lo_zyx":[0,0,0],"shape_zyx":[32,32,32]}]})");
    }
    write_file("winding.json", R"({"schema":"sprezzatura-winding-v1","ct":"ct.npy","readers":1,"writers":1})");
    auto infer = [&](const std::string& dir, const std::string& model, const std::string& error = {}) {
        const Args args{"winding", "--config", "winding.json", "--output", dir};
        auto result = cli(args, model, error);
        if (!error.empty())
            require(!fs::exists(Path(dir)/"winding-surface/winding_tiles.json"), "published rejected " + model);
        return result;
    };
    auto check_replay = [&](const Json& replay) {
        require(replay.at("windows_kept").integer() == 1 && replay.at("windows_inferred").integer() == 0,
                replay.dump());
    };
    winding_checkpoint("atlas.pt", Model::retired);
    infer("plan", "atlas.pt", "expected winding-surface v2 orientation head");
    winding_checkpoint("ramp.pt", Model::ramp);
    const auto winding = infer("plan", "ramp.pt");
    const auto identity = read_json("plan/winding-surface/winding_receipt.json").at("identity");
    require(winding.at("status").str() == "READY" && winding.at("windows_inferred").integer() == 1 &&
            winding.at("requested_engine").str() == "eager" && winding.at("effective_engine").str() == "native" &&
            identity.at("runtime").at("devices").at("cpu").at("engine").str() == "native" &&
            identity.at("checkpoint_sha256").str() == digest("ramp.pt") &&
            identity.at("provider_sha256").str() == digest(worker), identity.dump());
    check_replay(infer("plan", "ramp.pt"));

    const auto surface = infer("v2", "surface.pt");
    require(surface.at("status").str() == "READY" && surface.at("sync").at("embedding_channels").integer() == 0,
            surface.dump());
    const Path v2 = "v2/winding-surface";
    const auto tiles = read_json(v2/"winding_tiles.json").at("tiles").array();
    require(tiles.size() == 1, "expected one surface tile");
    check_surface_mutations(check_surface(v2, tiles[0]), tiles[0]);
    check_replay(infer("v2", "surface.pt"));
    for (std::string fault : {"heads.Q.0.weight", "heads.Q.3.bias", "backbone.blocks.0.attn.qkv.weight",
                              "decoder.block_48.skip.weight", "shape", "extra"}) {
        const auto model = "bad-" + fault + ".pt";
        winding_checkpoint(model, Model::surface, fault);
        if (fs::exists(quant))
            run({quant, "cpu", "winding", model, "32", "bf16"}, digest(model), {}, 30, "model/EMA mismatch");
        const auto key = fault == "shape" ? "heads.band.bias" : fault == "extra" ? "heads.phi_24.bias" : fault;
        infer("bad", model, "winding-surface v2 model/EMA mismatch for " + key);
    }

    write_file("source.json", R"({
        "schema":"sprezzatura-native-v1","frame":"synthetic/ramp","calibration":"synthetic CT ramp","sheet_step":1,
        "grid":{"shape_zyx":[16,16,16],"origin_xyz":[0,0,0],"spacing_xyz":[16,16,16]},
        "fibres":{"fibre_pairs":"fibres/pairs.bin","origin_um":[0,0,0],"spacing_um":[8,8,8]},
        "winding_manifest":"plan/winding-surface/winding_tiles.json",
        "solver":{"method":"schwarz","chunk":32,"spill_rows":true}})");
    write_file("volume.json", R"({
        "schema":"sprezzatura-volume-v1","source":"source.json","ct":"ct.npy",
        "ct_grid":{"origin_xyz":[0,0,0],"spacing_xyz":[8,8,8]},
        "surface":{"slab_cells":4,"level":-1.65,"pitch_um":9,"offsets_um":[-8,0,8]}})");
    const Args scroll{"scroll", "run", "--config", "volume.json", "--output", "out"};
    auto pause = scroll;
    pause.insert(pause.end(), {"--sweeps", "0"});
    const auto paused = cli(pause);
    require(paused.dump() == R"({"solve_sweeps":0,"stage":"solve","status":"PAUSED"})", paused.dump());
    const auto volume = cli(scroll);
    const auto solve = read_json("out/solve/complete/receipt.json");
    require(volume.at("status").str() == "COMPLETE" && volume.at("global_converged").boolean() &&
            volume.at("stencil_rows").size_value() == count && solve.at("spill_rows").boolean() &&
            volume.at("relative").number() <= 1e-8 && solve.at("rtol").number() == 1e-8, volume.dump());
    const auto field = field_values("out", solve, volume);
    const auto mesh = read_json("out/products/mesh/receipt.json").at("result");
    require(mesh.at("faces").size_value() && mesh.at("vertices").size_value(), mesh.dump());
    const Path tifxyz = "products/render/data/tifxyz", product = "out"/tifxyz;
    const auto verify = cli({"verify-tifxyz", "--source", fs::absolute(product)});
    require(verify.at("status").str() == "PASS" && verify.at("physical_review").str() == "unassessed", verify.dump());
    const auto meta = read_json(product/"meta.json");
    const auto center = check_render(product, meta);
    require(cli(scroll).dump() == volume.dump(), "reopening changed the volume receipt");

    // Remove only the fibre observations. Compare both channels on jointly valid pixels.
    auto source = read_json("source.json").object(), config = read_json("volume.json").object();
    source.erase("fibres");
    config["source"] = Json("control-source.json"s);
    write_file("control-source.json", Json(source).dump());
    write_file("control.json", Json(config).dump());
    const auto control = cli({"scroll", "run", "--config", "control.json", "--output", "control"});
    require(control.at("global_converged").boolean() && !control.at("stencil_rows").integer() &&
            control.at("field_sha256").str() != volume.at("field_sha256").str(), control.dump());
    require(field != field_values("control", read_json("control/solve/complete/receipt.json"), control),
            "identical fields with and without fibres");
    const auto control_meta = read_json("control"/tifxyz/"meta.json");
    require(control_meta.at("shape_yx").dump() == meta.at("shape_yx").dump(), control_meta.dump());
    const auto comparison = check_render("control"/tifxyz, control_meta);
    for (int channel : {0, 1}) {
        bool changed = false;
        for (const auto& [i, values] : center)
            if (comparison.contains(i) && comparison.at(i)[channel] != values[channel]) changed = true;
        require(changed, channel ? "no shared center layer difference" : "no shared X difference");
    }
    Json::Object tiffs, summary;
    for (const auto& entry : fs::recursive_directory_iterator(product))
        if (entry.path().extension() == ".tif")
            tiffs[entry.path().lexically_relative(product).string()] = Json(digest(entry.path()));
    for (auto key : {"field_sha256", "global_converged", "physical_review", "relative", "status", "stencil_rows"})
        summary[key] = volume.at(key);
    const Json report(Json::Object{
        {"qual_pairs", volume.at("stencil_rows")}, {"pairs_sha256", Json(digest("fibres/pairs.bin"))},
        {"winding_windows", winding.at("windows_inferred")}, {"surface_v2_sha256", tiles[0].at("sha256")},
        {"mesh", mesh}, {"mesh_sha256", Json(digest("out/products/mesh/data/mesh.obj"))},
        {"ct_pixels", meta.at("ct_pixels")}, {"tiff_sha256", Json(tiffs)}, {"volume", Json(summary)}});
    write_file("report.json", report.dump() + '\n');
}
} // namespace inference

int main(int argc, char** argv) try {
    using namespace inference;
    require(argc == 2 || (argc == 3 && argv[2] == "--qualify-ridge"s) || (argc == 4 && argv[2] == "--provider"s),
            "usage: native_inference_chain CLI [--provider WORKER] | WORKER --qualify-ridge");
    const auto binary = fs::canonical(argv[1]);
    const auto provider = argc == 4 ? fs::canonical(argv[3]) : Path{};
    Workspace workspace;
    auto test = [&] {
        if (argc == 3) {
            for (bool mirror : {false, true}) crossed_layers(binary, true, mirror);
        } else exercise(binary, provider);
    };
#ifdef __linux__
    check_supervisor();
    require(offline(test), "SDK-055: socket or connect attempted in offline test");
#else
    require(argc == 3, "SDK-055 requires Linux seccomp user notification");
    test();
#endif
    if (argc != 3) std::cout << read_file("report.json");
    return 0;
} catch (const std::exception& e) {
    std::cerr << "native_inference_chain: " << e.what() << '\n';
    return 1;
}
