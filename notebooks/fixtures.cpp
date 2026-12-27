// Small analytical inputs and solver comparisons for the Bash notebooks.
#include "wf/arrays.hpp"
#include "wf/multi_turn.hpp"
#include "wf/solve.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <png.h>
#include <sqlite3.h>
#include <tiffio.h>

using namespace wf::flow;
using namespace std;
constexpr double tau = 2 * numbers::pi;

template<class T> T number(string_view text) {
    T n;
    const auto [p, ec] = from_chars(text.begin(), text.end(), n);
    if (ec != errc{} || p != text.end() || !isfinite(n)) throw invalid_argument("invalid number");
    return n;
}

Array grid(size_t z, size_t y, size_t x, double value = 0) {
    if (!x || !y || !z || x > 16777216 / y / z) throw invalid_argument("invalid fixture shape");
    return {{z,y,x}, vector<double>(z*y*x, value)};
}

Array vector_field(const Array& scalar, size_t axis, double value) {
    auto dims = scalar.shape;
    dims.push_back(3);
    Array result{dims, vector<double>(3*scalar.data.size())};
    for (size_t i = axis; i < result.data.size(); i += 3) result.data[i] = value;
    return result;
}

void winding(int tile) {
    const bool imported = tile == 2;
    const double sign = tile == 1 ? -1 : 1;
    auto a = imported ? grid(4,6,32,1) : grid(6,8,16,1);
    save_array("feather.npy", a, "<f4");
    save_array("normal_xyz.npy", vector_field(a,0,sign), "<f4");
    save_array("grad_phi_xyz.npy", vector_field(a,0,sign*(imported ? .25 : .125)), "<f4");
    for (auto& v : a.data) v = imported ? 1 : .95;
    save_array("surface_prob.npy", a, "<f4");
    for (size_t i = 0; i < a.data.size(); ++i)
        a.data[i] = imported ? .5*(i%32) : sign*.25*(i%16 + tile*8);
    save_array("phase.npy", a, imported ? "<f8" : "<f4");
}

void lasagna() {
    auto a = grid(6,8,12,1);
    save_array("normals.npy", vector_field(a,2,1), "<f4");
    save_array("tangents.npy", vector_field(a,0,1), "<f4");
    save_array("support.npy", a, "<f4");
    save_array("density.npy", grid(6,8,12,.8), "<f4");
    save_array("presence.npy", grid(6,8,12,.9), "<f4");
    for (size_t i = 0; i < a.data.size(); ++i) a.data[i] = (i/96)/5.;
    save_array("phase.npy", a, "<f4");
}

void observations() {
    auto a = grid(12,16,48,1);
    save_array("weights.npy", a);
    a.data.back() = 0;
    save_array("observed.npy", a, "|b1");
    save_array("target.npy", vector_field(a,0,.25));
    fill(a.data.begin(), a.data.end(), NAN);
    a.data[0] = 1;
    save_array("fixed.npy", a);
    save_array("pairs.npy", {{2,2},{0,1,10,11}}, "<u8");
}

void turns(bool splice) {
    const size_t rows = splice ? 5 : 4;
    const double center = splice ? 32 : 50;
    for (int t = 0; t < 2; ++t) {
        Array xyz{{rows,32,3},{}}, mask{{rows,32},{}}, patch{{rows,10,3},{}};
        for (size_t z = 0; z < rows; ++z) {
            for (int i = 0; i < 32; ++i) {
                const double angle = tau*(i+.5)/32, r = 10*(1+t);
                const Vec point{center+r*cos(angle), center+r*sin(angle), z*(splice ? 2. : 4.)};
                xyz.data.insert(xyz.data.end(), point.begin(), point.end());
                mask.data.push_back(!(splice && !t && i >= 8 && i < 14));
                if (i >= 6 && i < 16) patch.data.insert(patch.data.end(), point.begin(), point.end());
            }
        }
        const auto name = "turn" + to_string(t);
        save_array(name+".npy", xyz);
        save_array(name+"_mask.npy", mask, "|u1");
        if (splice && !t) {
            save_array("patch.npy", patch);
            save_array("patch_mask.npy", {{rows,10},vector<double>(10*rows,1)}, "|u1");
        }
    }
}

// A smooth radial winding field. The angle correction makes one Archimedean spiral.
void joint_scan(int h) {
    if (h!=1 && h!=-1) throw invalid_argument("invalid winding sense");
    auto w=grid(14,112,112), ct=w;
    for (size_t i=0;i<w.data.size();++i) {
        const double x=double(i%112)-56, y=double(i/112%112)-56;
        w.data[i]=hypot(x,y)/9-1;
        ct.data[i]=120+20*cos(tau*(w.data[i]-h*atan2(y,x)/tau-.35));
    }
    save_array("field.npy",w);
    save_array("observed.npy",grid(14,112,112,1),"|b1");
    save_array("ct.npy",ct,"<f4");
    ofstream out("fibres.bin",ios::binary);
    out.exceptions(ios::badbit|ios::failbit);
    out.write("SPZFIBR1",8);
    for (int k=1;k<=3;++k) for (int i=0;i<32;++i) for (int family:{0,1}) {
        const uint32_t n=family ? 13 : 2;
        out.put(char(family));
        out.write(reinterpret_cast<const char*>(&n),4);
        for (uint32_t j=0;j<n;++j) {
            const double t=(i+(family ? j/12. : .5))/32, r=9*(k+1.35+h*t);
            const float point[]={float(56+r*cos(tau*t)),float(56+r*sin(tau*t)),family ? 6.f : float(j*13)};
            out.write(reinterpret_cast<const char*>(point),sizeof(point));
        }
    }
}

void spiral() {
    auto field = grid(6,48,48), mask = field, prob = field, dirs = vector_field(field,0,0);
    for (size_t i = 0; i < field.data.size(); ++i) {
        const double x = (i%48)*10.-240, y = (i/48%48)*10.-240, r = hypot(x,y);
        double angle = atan2(y,x);
        if (angle < 0) angle += tau;
        const double base = r/40 + angle/tau;
        field.data[i] = base + .002*x;
        mask.data[i] = r >= 25 && r <= 200;
        prob.data[i] = .9 - .8*abs(sin(tau*base));
        dirs.data[3*i] = -sin(angle);
        dirs.data[3*i+1] = cos(angle);
    }
    save_array("field.npy", field);
    save_array("mask.npy", mask, "|u1");
    save_array("prob.npy", prob);
    save_array("directors.npy", dirs);
    Array chains{{80*25,5},{}};
    for (int id = 0; id < 80; ++id) {
        for (int step = 0; step < 25; ++step) {
            const double angle = .2 + step*.08, r = 60 + id%8*15;
            chains.data.insert(chains.data.end(), {double(id), 240+r*cos(angle), 240+r*sin(angle),
                                                   10.+(id/8%4)*10, 1.});
        }
    }
    save_array("chains.npy", chains);
}

void png(const char* path, Array a) {
    for (double& v : a.data) if (!isfinite(v)) v = 0;
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = a.shape.at(2);
    image.height = a.shape.at(1);
    image.format = PNG_FORMAT_GRAY;
    const auto [lo, hi] = minmax_element(a.data.begin(), a.data.end());
    vector<unsigned char> pixels;
    for (double x : a.data)
        pixels.push_back(*hi == *lo ? (*hi > 0 ? 255 : 0) : lround(255*((x-*lo)/(*hi-*lo))));
    if (!png_image_write_to_file(&image, path, 0, pixels.data(), 0, nullptr))
        throw runtime_error(image.message);
    cout << path << " range: " << *lo << " to " << *hi << '\n';
}

Array read_layer(const char* input) {
    unique_ptr<TIFF,decltype(&TIFFClose)> file(TIFFOpen(input, "r"), TIFFClose);
    uint32_t w = 0, h = 0;
    uint16_t bits = 0, samples = 0, format = 0;
    auto* tif = file.get();
    if (!tif || !TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w) || !TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h) ||
        !TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &samples) || samples != 1 ||
        !TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &format) ||
        !TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &bits) ||
        !((bits == 8 && format == SAMPLEFORMAT_UINT) || (bits == 32 && format == SAMPLEFORMAT_IEEEFP)))
        throw runtime_error("expected a grayscale mask or a float layer");
    uint32_t tw = 0, th = 0;
    if (!TIFFGetField(tif, TIFFTAG_TILEWIDTH, &tw) || !TIFFGetField(tif, TIFFTAG_TILELENGTH, &th) ||
        !tw || !th || !w || !h) throw runtime_error("expected a tiled image");
    Array a{{1,h,w},vector<double>(size_t(h)*w)};
    vector<float> tile(size_t(tw)*th);
    for (size_t y = 0; y < h; y += th) {
        for (size_t x = 0; x < w; x += tw) {
            if (TIFFReadTile(tif, tile.data(), x, y, 0, 0) != TIFFTileSize(tif))
                throw runtime_error("cannot decode layer");
            for (size_t j = 0; j < th && y+j < h; ++j) {
                for (size_t i = 0; i < tw && x+i < w; ++i) {
                    const auto k = j*tw+i;
                    a.data[(y+j)*w+x+i] = bits == 8 ? reinterpret_cast<unsigned char*>(tile.data())[k] : tile[k];
                }
            }
        }
    }
    return a;
}

void layer(const char* input, const char* output) {
    png(output, read_layer(input));
}

Array middle(const char* path) {
    const auto dims = array_shape(path);
    if (dims.size() != 3) throw invalid_argument("expected ZYX");
    const auto z = dims[0]/2;
    return load_crop(path, {z,0,0}, {z+1,dims[1],dims[2]});
}

void field_range(const char* field_path, const char* mask_path) {
    const auto dims = array_shape(field_path);
    if (dims.size() != 3 || !dims[0] || !dims[1] || !dims[2])
        throw invalid_argument("expected non-empty ZYX field");
    if (mask_path && array_shape(mask_path) != dims)
        throw invalid_argument("mask shape differs from field");
    const size_t nz = dims[0], ny = dims[1], nx = dims[2];
    const size_t step_z = max<size_t>(1, nz / 64);
    const size_t plane = ny * nx;
    const size_t approx_planes = (nz + step_z - 1) / step_z;
    const size_t approx_total = approx_planes * plane;
    const size_t stride = max<size_t>(1, approx_total / 1048576);
    double lo = numeric_limits<double>::infinity();
    double hi = -numeric_limits<double>::infinity();
    size_t sampled_planes = 0;
    size_t count = 0;
    vector<double> samples;
    samples.reserve(min<size_t>(approx_total, 1048576));
    for (size_t z = 0; z < nz; z += step_z) {
        const auto f = load_crop(field_path, {z, 0, 0}, {z + 1, ny, nx});
        Array m;
        if (mask_path) m = load_crop(mask_path, {z, 0, 0}, {z + 1, ny, nx});
        for (size_t i = 0; i < f.data.size(); ++i) {
            if (mask_path && m.data[i] == 0.0) continue;
            const double v = f.data[i];
            if (!isfinite(v)) continue;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
            if (count % stride == 0) samples.push_back(v);
            ++count;
        }
        ++sampled_planes;
    }
    if (!count || samples.empty()) throw runtime_error("no finite observed values in field");
    sort(samples.begin(), samples.end());
    auto q = [&](double p) {
        const size_t idx = min(samples.size() - 1, static_cast<size_t>(p * double(samples.size() - 1)));
        return samples[idx];
    };
    cout << setprecision(12)
         << "{\"shape\":[" << nz << ',' << ny << ',' << nx << "],"
         << "\"sampled_planes\":" << sampled_planes << ','
         << "\"count\":" << count << ','
         << "\"min\":" << lo << ','
         << "\"p05\":" << q(0.05) << ','
         << "\"p50\":" << q(0.50) << ','
         << "\"p95\":" << q(0.95) << ','
         << "\"max\":" << hi << ','
         << "\"span\":" << (hi - lo) << "}\n";
}

void compare(char** args) {
    const auto z = number<size_t>(args[0]), y = number<size_t>(args[1]), x = number<size_t>(args[2]);
    auto truth = grid(z,y,x);
    Observations obs{vector_field(truth,0,.25), grid(z,y,x,1), grid(z,y,x,1)};
    for (size_t i = 0; i < truth.data.size(); ++i) {
        const double u = .4*(i/x%y), v = .3*(i/x/y);
        truth.data[i] = .5*(i%x) + .1*sin(u)*cos(v);
        obs.target.data[3*i+1] = .02*cos(u)*cos(v);
        obs.target.data[3*i+2] = -.015*sin(u)*sin(v);
    }
    Constraints c;
    c.fixed = grid(z,y,x,NAN);
    c.fixed.data[0] = 0;
    const Geometry g{{0,0,0},{2,2,2}};
    SolveOptions options;
    options.rtol = number<double>(args[3]);
    options.maxiter = number<size_t>(args[4]);
    cout << "Solver iterations seconds relative_residual converged max_error\n";
    auto run = [&](const string& label, auto fn, const SolveOptions& opt) {
        const auto start = chrono::steady_clock::now();
        auto s = fn(obs,g,opt,c);
        const chrono::duration<double> elapsed = chrono::steady_clock::now() - start;
        double error = 0;
        for (size_t i = 0; i < truth.data.size(); ++i)
            error = max(error, abs(s.field.data.at(i)-truth.data[i]));
        cout << label << ' ' << s.iterations << ' ' << elapsed.count() << ' '
             << s.residual/s.scale << ' ' << boolalpha << s.converged << ' ' << error << '\n';
    };
    auto cpu = options;
    cpu.field_atol = 1e-7;
    run("cpu-jacobi", solve_certified, cpu);
    cpu.field_atol = 0;
    for (const string p : {"amg","spectral"}) {
        cpu.preconditioner = p;
        run("cpu-"+p, solve, cpu);
    }
    if (string_view(args[10]) == "cuda:0") {
        auto gpu = options;
        gpu.device = args[10];
        run("cuda-jacobi", solve, gpu);
    }
    auto schwarz = options;
    schwarz.preconditioner = "amg";
    schwarz.chunk = number<size_t>(args[5]);
    schwarz.halo = number<size_t>(args[6]);
    schwarz.coarse_factor = number<size_t>(args[7]);
    schwarz.coarse_kind = args[8];
    schwarz.local_rtol = schwarz.rtol/100;
    schwarz.maxiter = min<size_t>(256, options.maxiter);
    run("schwarz-"+schwarz.coarse_kind,
        [](const Observations& o, const Geometry& geo, const SolveOptions& opt, const Constraints& con) {
            return solve_schwarz(o, geo, opt, con);
        },
        schwarz);
    obs.target.data[3*((z/2*y+y/2)*x+x/2)] += 25;
    options.rtol = 1e-8;
    options.robust_delta = number<double>(args[9]);
    run("huber-relations", solve_relations, options);
}

int main(int argc, char** argv) try {
    const string op = argc > 1 ? argv[1] : "";
    if (op == "ct" && argc == 5) {
        auto ct = grid(number<size_t>(argv[2]), number<size_t>(argv[3]), number<size_t>(argv[4]));
        for (size_t i = 0; i < ct.data.size(); ++i) ct.data[i] = i%ct.shape[2]%4 < 2 ? 255 : 0;
        save_array("ct.npy", ct, "|u1");
    } else if (op == "winding" && argc == 3) winding(number<int>(argv[2]));
    else if (op == "lasagna") lasagna();
    else if (op == "arrival") {
        auto a = grid(8,12,16,1);
        save_array("support.npy", a, "|b1");
        save_array("directions.npy", vector_field(a,0,1));
        for (size_t i = 0; i < a.data.size(); ++i) a.data[i] = i%16 == 0;
        save_array("seeds.npy", a, "|b1");
    } else if (op == "observations") observations();
    else if (op == "merge") {
        auto a = grid(6,8,16,1);
        save_array("m.npy", a, "|b1");
        for (size_t i = 0; i < a.data.size(); ++i) a.data[i] = (i%16)*.25;
        save_array("t0.npy", a);
        for (double& v : a.data) v = 3-v;
        save_array("t1.npy", a);
        auto prior = grid(6,8,24);
        for (size_t i = 0; i < prior.data.size(); ++i) prior.data[i] = .25*(i%24);
        save_array("prior.npy", prior);
    } else if (op == "spiral") spiral();
    else if (op == "joint-cut-mask" && argc == 2) {
        // An observation gap along the +X ray, without changing the spiral geometry.
        auto support=grid(14,112,112,1);
        for (size_t i=0;i<support.data.size();++i)
            if (i%112>56 && abs(double(i/112%112)-56)<6) support.data[i]=0;
        save_array("weak.npy",support,"|b1");
    }
    else if (op == "joint-scan" && argc == 3) joint_scan(number<int>(argv[2]));
    else if (op == "ranges" && argc == 3) {
        const double step = number<double>(argv[2]);
        auto a = grid(5,32,32), mask = a;
        for (size_t i = 0; i < a.data.size(); ++i) {
            const double r = hypot(2.*(i%32)-32, 2.*(i/32%32)-32);
            a.data[i] = step*(r/10);
            mask.data[i] = !(i%32 == 21 && i/32%32 == 16);
        }
        save_array("field.npy", a);
        save_array("mask.npy", mask, "|u1");
        turns(true);
    } else if (op == "quality") {
        turns(false);
        auto a = grid(1,64,64);
        for (size_t i = 0; i < a.data.size(); ++i) a.data[i] = 4*(i%64);
        png("0-0.png", a);
    } else if (op == "layer" && argc == 4) layer(argv[2],argv[3]);
    else if (op == "hybrid" && argc == 6) wf::flow::run_joint_hybrid(argv[2],argv[3],argv[4],number<double>(argv[5]));
    else if (op == "ct-first" && argc == 4) wf::flow::run_joint_ct_surfaces(argv[2],number<double>(argv[3]));
    else if (op == "track-3d" && argc >= 3 && argc <= 8) {
        const std::string guard=argc>=4 ? argv[3] : "false";
        if (guard!="true" && guard!="false") throw invalid_argument("Expected a boolean tracking guard");
        const std::string recover=argc>=6 ? argv[5] : "false";
        if (recover!="true" && recover!="false") throw invalid_argument("Expected a boolean recovery mode");
        const std::string pairs=argc==8 ? argv[7] : "false";
        if (pairs!="true" && pairs!="false") throw invalid_argument("Expected a boolean paired mode");
        wf::flow::run_joint_track_3d(argv[2],guard=="true",argc>=5 ? number<double>(argv[4]) : 0,recover=="true",
                        argc>=7 ? number<double>(argv[6]) : .02,pairs=="true");
    }
    else if (op == "turn-maps" && (argc == 4 || argc == 5))
        wf::flow::render_joint_turn_maps(argv[2],argv[3],read_layer,argc == 5 ? argv[4] : "positive_x");
    else if (op == "range" && (argc == 3 || argc == 4)) field_range(argv[2], argc == 4 ? argv[3] : nullptr);
    else if (op == "preview" && (argc == 3 || argc == 4)) {
        auto a = middle(argv[2]);
        png("field.png", a);
        if (argc == 4) {
            auto b = middle(argv[3]);
            if (a.shape != b.shape) throw invalid_argument("incompatible correction");
            png("corrected.png", b);
            for (size_t i = 0; i < b.data.size(); ++i) b.data[i] -= a.data[i];
            png("delta.png", b);
        }
    } else if (op == "compare" && argc == 13) compare(argv+2);
    else if (op == "compare-fields" && argc == 4) {
        const auto a = load_array(argv[2]), b = load_array(argv[3]);
        if (a.shape != b.shape) throw invalid_argument("different field shapes");
        double error = 0;
        for (size_t i = 0; i < a.data.size(); ++i) {
            const double delta = abs(a.data[i]-b.data[i]);
            if (!(delta <= 1e-6)) throw runtime_error("different field solutions");
            error = max(error, delta);
        }
        cout << "Maximum field difference: " << error << '\n';
    }
    else if (op == "rows") {
        auto weights = grid(1,4,8,1);
        Constraints c;
        c.fixed = grid(1,4,8,NAN);
        c.fixed.data[0] = 1;
        prepare_rows("ramp.rows", {vector_field(weights,0,.25),weights,weights}, {{0,0,0},{2,2,2}}, c);
    } else if (op == "npz" && argc == 3) {
        for (auto& key : npz_keys(argv[2])) {
            cout << key << ':';
            const auto a = load_npz(argv[2],key);
            for (auto dim : a.shape) cout << ' ' << dim;
            cout << '\n';
        }
    } else if (op == "afv" && argc == 3) {
        sqlite3* db = nullptr;
        auto print = [](void*, int, char** row, char**) {
            cout << "AFV rows: " << row[0] << " IDs: " << (row[1] ? row[1] : "-")
                 << " to " << (row[2] ? row[2] : "-") << '\n';
            return 0;
        };
        if (sqlite3_open_v2(argv[2], &db, SQLITE_OPEN_READONLY, nullptr) ||
            sqlite3_exec(db, "SELECT COUNT(*), MIN(id), MAX(id) FROM fibers", print, nullptr, nullptr)) {
            const string message = sqlite3_errmsg(db);
            sqlite3_close(db);
            throw runtime_error(message);
        }
        sqlite3_close(db);
    } else throw invalid_argument("unknown notebook fixture or wrong argument count");
} catch (const exception& error) {
    cerr << error.what() << '\n';
    return 1;
}
