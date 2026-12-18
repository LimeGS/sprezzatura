#include "quality.hpp"
#include "npz.hpp"
#include "wf/arrays.hpp"

#include <fstream>
#include <iostream>
#include <numbers>
#include <numeric>
#include <sqlite3.h>
#include <tiffio.h>
#include <unistd.h>
#include <zlib.h>

namespace {
using namespace fq;
#define CHECK(test) require((test), "failed: " #test)

struct Fixture {
    const Scene scene{120,4,3};
    const Synthetic planted = synth(scene,0.25);
    const Curves refs = scene.reference();
    const Curves& perfect = planted.tracers.at(0).second;
    const Curves& fragmented = planted.tracers.at(1).second;
    const Curves& jumper = planted.tracers.at(2).second;
    const Curves& switcher = planted.tracers.at(3).second;
    const Curves& drifter = planted.tracers.at(4).second;
};

void sheet_checks(const Fixture& f) {
    CHECK(f.planted.jumps == 20 && f.planted.switches == 25 && f.fragmented.size() == 503);
    // Same low 32 bits as seed 3; truncating the seed would repeat that scene.
    const auto high = synth(Scene{120,4,4294967299ULL});
    CHECK(high.jumps == 11 && high.switches == 16 && high.tracers.at(1).second.size() == 500);
    auto label = f.scene.winding();
    auto still = score_labelled(f.perfect,label);
    auto jump = score_labelled(f.jumper,label);
    auto drift = score_labelled(f.drifter,label);
    CHECK(still.at("sheet_jumps").integer() == 0);
    CHECK(jump.at("sheet_jumps").size_value() == f.planted.jumps);
    CHECK(drift.at("sheet_jumps").integer() == 0);
    const auto base = still.at("drift_wraps_per_1000_vox").number();
    CHECK(drift.at("drift_wraps_per_1000_vox").number() > 5*base);
    CHECK(jump.at("drift_wraps_per_1000_vox").number() <= 1.5*base);

    Values arc(200), w(200);
    std::iota(arc.begin(),arc.end(),0.);
    std::fill(w.begin()+100,w.begin()+106,1);
    CHECK(step_events(w,arc).empty());
    std::fill(w.begin()+100,w.end(),1);
    CHECK(step_events(w,arc).size() == 1);
    std::fill(w.begin()+100,w.end(),0.5);
    CHECK(step_events(w,arc).empty());

    ConsensusParams cp{f.scene.spacing};
    auto jumps = [&](const Curves& curves) { return consensus_shift(curves,cp).at("consensus_jumps").size_value(); };
    CHECK(jumps(f.perfect) == 0);
    CHECK(jumps(f.switcher) == 0);
    auto one = consensus_shift(f.jumper,cp), three = consensus_shift(f.jumper,cp,3);
    const auto found = one.at("consensus_jumps").size_value();
    CHECK(found >= 0.85*f.planted.jumps && found <= f.planted.jumps);
    CHECK(found == 18); // Python baseline c48d8c1, size 120 and seed 3.
    for (auto key : {"consensus_jumps","curves_with_most_consensus_jumps"})
        CHECK(one.at(key).dump() == three.at(key).dump());
    CHECK(std::abs(one.at("consensus_scored_length_vox").number() -
                   three.at("consensus_scored_length_vox").number()) < 0.5e-6);

    // default_rng(5).permutation(80), with every second curve reversed.
    constexpr size_t order[]{30,72,47,29,4,70,38,66,32,79,55,44,24,11,60,57,49,12,27,17,39,21,35,46,
        22,26,9,65,31,58,42,41,6,0,34,18,20,71,59,13,28,51,2,62,73,36,77,54,7,23,74,75,69,43,45,19,
        67,14,56,25,33,3,48,76,8,61,1,16,78,52,53,50,68,5,15,10,63,64,37,40};
    CHECK(std::size(order) == f.jumper.size());
    Curves flipped;
    for (auto k : order) {
        flipped.push_back(f.jumper.at(k));
        auto& xyz = flipped.back().xyz;
        if (!(flipped.size()%2)) std::reverse(xyz.begin(),xyz.end());
    }
    CHECK(jumps(flipped) == found);
    for (bool near_end : {false,true}) {
        auto curves = f.refs;
        auto it = std::find_if(curves.begin(),curves.end(),[](auto& c){ return c.id == "H1-4"; });
        CHECK(it != curves.end());
        auto& xyz = it->xyz;
        const auto n = f.refs[it-curves.begin()].xyz.size();
        double center = near_end ? (n-1)*0.5-12 : 12;
        for (size_t i = 0; i < n; ++i)
            xyz[i][2] += f.scene.spacing*std::clamp((i*0.5-center+6)/12,0.,1.);
        CHECK(jumps(curves) == 1);
        std::reverse(xyz.begin(),xyz.end());
        CHECK(jumps(curves) == 1);
        CHECK(xyz.size() == n);
    }
}

void curved_sheets() {
    Curves curved;
    for (int si = 0; si < 4; ++si) {
        double r = 13+11*si, rh = r+2;
        const int n = int(std::ceil(3.1*rh));
        for (int zi = 0; zi < 9; ++zi) for (int pi = 0; pi <= zi%2; ++pi) {
            std::string id = "H-"+std::to_string(si)+"-"+std::to_string(zi)+"-"+std::to_string(pi);
            Curve c{id,{},"H"};
            int a = pi ? n/2+4 : 0, b = zi%2 && !pi ? n/2-4 : n;
            for (int i = a; i < b; ++i) {
                double t = (3.1/(n-1))*i;
                c.xyz.push_back({rh*std::cos(t),rh*std::sin(t),10+zi*12.5});
            }
            curved.push_back(std::move(c));
        }
        for (int ti = 0; ti < 16; ++ti) {
            double t = 0.1+(2.9/15)*ti;
            Curve c{"V-"+std::to_string(si)+"-"+std::to_string(ti),{},"V"};
            for (double z = 4; z <= 116; ++z) c.xyz.push_back({r*std::cos(t),r*std::sin(t),z});
            curved.push_back(std::move(c));
        }
    }
    auto clean = consensus_shift(curved,{11});
    CHECK(clean.at("consensus_jumps").integer() == 0);
    CHECK(clean.at("consensus_scored_length_vox").number() > 0);
    Curve jump{"JUMPER",{},"H"};
    for (int i = 0; i < 80; ++i) {
        double t = (3.1/79)*i;
        double r = 26+11*std::clamp((t-1.35)/0.35,0.,1.);
        jump.xyz.push_back({r*std::cos(t),r*std::sin(t),60});
    }
    curved.push_back(jump);
    auto result = consensus_shift(curved,{11});
    CHECK(result.at("consensus_jumps").integer() == 1);
    CHECK(result.at("curves_with_most_consensus_jumps").array().at(0).str() == "JUMPER");
}

void reference_checks(const Fixture& f) {
    auto r = score(f.refs,f.perfect);
    CHECK(r.at("coverage").number() > 0.99);
    CHECK(r.at("same_chain_continuity").number() > 0.99);
    CHECK(r.at("reference_switches").integer() == 0 && r.at("restarts").integer() == 0);
    r = score(f.refs,f.switcher);
    CHECK(r.at("reference_switches").integer() > 0);
    CHECK(r.at("reference_switches").size_value() <= f.planted.switches);
    CHECK(r.at("reference_switches").size_value() == 21);
    r = score(f.refs,f.fragmented);
    CHECK(r.at("coverage").number() > 0.99);
    CHECK(r.at("same_chain_continuity").number() < 0.6);
    CHECK(r.at("restarts").size_value() > f.refs.size());
    CHECK(r.at("restarts").size_value() == 302);
    auto prefix = matched_prefix(f.refs,f.perfect,0.5);
    CHECK(coverage(f.refs,prefix) >= 0.5 && prefix.size() < f.perfect.size());
    prefix.pop_back();
    CHECK(coverage(f.refs,prefix) < 0.5);

    Curve bow{"bow",{},"H"}, inside{"t",{},"H"};
    for (double t = 0; t <= 60; t += 0.25) {
        double y = 10+25*std::sin(std::numbers::pi*t/60);
        bow.xyz.push_back({t,y,5});
        inside.xyz.push_back({t,std::min(y,29.5),5});
    }
    auto refs = clip({bow},{},{60,30,10}), trace = clip({inside},{},{60,30,10});
    CHECK(refs.size() == 2 && trace.size() == 1);
    CHECK(score(refs,trace).at("reference_switches").integer() == 0);
    Curve a{"a",{},"H"}, b{"b",{},"H"}, follow{"t",{},"H"};
    for (double t = 0; t <= 80; t += 0.25) {
        double y = 10+2.5*std::sin(t/6);
        a.xyz.push_back({t,10,5});
        b.xyz.push_back({t,y,5});
        follow.xyz.push_back({t,t < 40 ? y : 10,5});
    }
    CHECK(score({a,b},{follow}).at("reference_switches").integer() == 0);
}

void reference_limits() {
    auto line = [](std::string id, double y, double end = 40) {
        return Curve{std::move(id),{{0,y,0},{end,y,0}},"H"};
    };
    const auto a = line("a",0), b = line("b",4);
    const auto tie = score({a,b},{line("trace",2)});
    CHECK(tie.at("coverage").number() == 1);
    CHECK(tie.at("ambiguous_length_vox").number() == 40.5);
    CHECK(tie.at("reference_switches_per_1000_vox").is_null());
    const auto margin = score({a,b},{line("trace",1.5)});
    CHECK(margin.at("coverage").number() == 0.5);
    CHECK(margin.at("ambiguous_length_vox").number() == 0);
    CHECK(margin.at("sustained_support_vox").number() == 40.5);
    auto partial = [&](double end) { return score({a},{line("trace",0,end)}); };
    CHECK(partial(30).at("restarts").integer() == 0);
    CHECK(partial(29.5).at("restarts").integer() == 1);
    CHECK(partial(7.5).at("sustained_support_vox").number() == 8);
    CHECK(partial(7).at("sustained_support_vox").number() == 0);
    const Curves refs{line("long",0,12.2),line("short",10,8)};
    const double target = coverage(refs,{refs[0]});
    CHECK(target == 0.5988295261468756);
    CHECK(matched_prefix(refs,refs,target).size() == 2);
}

void report_checks(const Fixture& f) {
    Tracers selected{{"sheet_jumper",f.jumper},{"fragmented",f.fragmented},{"perfect",f.perfect}};
    auto result = evaluate(selected,8.64,&f.refs,f.scene.winding(),"truth");
    CHECK(result.at("ranking").dump() == R"(["perfect","fragmented","sheet_jumper"])");
    CHECK(summary(result).find("| 1 | perfect |") != std::string::npos);
    Curve c{"a",{{0,0,0},{5,0,0},{20,0,0},{25,0,0},{30,0,0}}};
    auto got = clip({c,c},{-1,-1,-1},{10,1,1});
    CHECK(got.size() == 2 && got.front().xyz.size() == 2);
    selected.insert(selected.begin(),{{"empty",{}},{"miss",{{"miss",{{0,0,0},{1,0,0}},"H"}}}});
    result = evaluate(selected,8.64,&f.refs,f.scene.winding(),"truth",f.scene.spacing);
    CHECK(result.at("ranking").dump() == R"(["perfect","fragmented","sheet_jumper","miss","empty"])");
    CHECK(!result.at("consensus_floor_on_reference").is_null());
    CHECK(result.at("consensus_floor_on_reference").at("consensus_jumps").integer() == 0);
    auto turn = geometry({{"bend",{{0,0,0},{20,0,0},{20,20,0}}}},8.64);
    CHECK(turn.at("sharp_turns").integer() == 1);

    auto lines = [](std::initializer_list<double> lengths) {
        Curves curves;
        for (double n : lengths) curves.push_back({std::to_string(curves.size()),{{0,0,0},{n,0,0}}});
        return curves;
    };
    auto half = geometry(lines({100,40,10,10,10,10,10,10}),10);
    CHECK(half.at("total_length_mm").number() == 2 && half.at("n50_mm").number() == 1);
    auto tie = evaluate({{"one",lines({205})},{"many",lines({100,45,10,10,10,10,10,10})}},10);
    CHECK(tie.at("tracers").at("many").at("geometry").at("total_length_mm").number() == 2.05);
    CHECK(tie.at("ranking").dump() == R"(["one","many"])");
    Curves long_set;
    for (int i = 1; i <= 129; ++i) long_set.push_back({std::to_string(i),{{0,0,0},{double(i%90+1),0,0}}});
    CHECK(geometry(long_set,10).at("total_length_mm").number() == 0x1.891eb851eb852p+5);
}

void metadata_headers(const Path& dir) {
    const double points[12]{};
    const int64_t offsets[]{0,2,4};
    for (std::string key : {"chain_ids","family"}) for (std::string dtype : {"<i8",">i8","<u8",">u8"}) {
        const bool sign = dtype[1] == 'i';
        std::array<uint64_t,2> ids = sign ? std::array<uint64_t,2>{uint64_t(INT64_MIN),INT64_MAX}
                                          : std::array<uint64_t,2>{0,UINT64_MAX};
        if (dtype[0] == '>') for (auto& v : ids) {
            auto* bytes = reinterpret_cast<unsigned char*>(&v);
            std::reverse(bytes,bytes+8);
        }
        wf::nn::Npz npz;
        npz.add(key,dtype.c_str(),{2},ids.data(),sizeof ids);
        npz.add("points_xyz","<f8",{4,3},points,sizeof points);
        npz.add("offsets","<i8",{3},offsets,sizeof offsets);
        const auto bytes = npz.finish();
        auto path = dir/"header.npz";
        auto write = [&](std::string header, bool corrupt = false) {
            std::string zip(reinterpret_cast<const char*>(bytes.data()),bytes.size());
            const auto body = zip.find("\x93NUMPY"), start = body+10;
            auto length = zip.find('\n',start)-start;
            CHECK(header.size() <= length);
            header.resize(length,' ');
            zip.replace(start,length,header);
            // Recompute both CRCs so rejection tests isolate the header grammar.
            const uint32_t crc = crc32(0,reinterpret_cast<const Bytef*>(zip.data()+body),10+length+1+sizeof ids);
            for (auto pos : {size_t{14},zip.find("PK\1\2")+16})
                zip.replace(pos,4,reinterpret_cast<const char*>(&crc),4);
            if (corrupt) zip[start+length+1] ^= 1;
            std::ofstream(path,std::ios::binary).write(zip.data(),zip.size());
        };
        auto prefix = "{'descr': '"+dtype+"', 'fortran_order': ";
        const auto valid = prefix+"False, 'shape': (2,)}";
        write(valid);
        const auto curves = load_any(path);
        auto text = [&](size_t i) { return key == "chain_ids" ? curves.at(i).id : curves.at(i).family; };
        CHECK(text(0) == (sign ? "-9223372036854775808" : "0"));
        CHECK(text(1) == (sign ? "9223372036854775807" : "18446744073709551615"));
        for (bool corrupt : {false,true}) {
            write(corrupt ? valid : prefix+"None, 'shape': (2,), }",corrupt);
            bool rejected = false;
            try { load_any(path); } catch (const std::invalid_argument&) { rejected = true; }
            CHECK(rejected);
        }
    }
}

void deflated_ids(const Path& path, std::string zip) {
    // Wrap the last NPY member in one final, uncompressed DEFLATE block.
    const auto local = zip.rfind("PK\3\4"), body = zip.rfind("\x93NUMPY");
    const auto size = zip.find("PK\1\2")-body;
    CHECK(size < 250);
    zip.insert(body,{1,char(size),0,char(~size),char(0xff)});
    const auto central = zip.rfind("PK\1\2");
    zip[local+8] = zip[central+10] = Z_DEFLATED;
    zip[local+18] = zip[central+20] = char(size+5);
    const auto directory = body+size+5;
    for (size_t i = 0; i < 4; ++i) zip[zip.size()-6+i] = char(directory >> (8*i));
    auto read = [&] {
        std::ofstream(path,std::ios::binary).write(zip.data(),zip.size());
        return load_any(path);
    };
    CHECK(read().at(0).id == "18446744073709551615");
    auto rejected = [&] {
        try { read(); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    zip[body] = 0; // Clear BFINAL without changing the payload, lengths or CRCs.
    CHECK(rejected());
    zip[body] = 1;
    zip[local+22] = zip[central+24] = char(size+1);
    zip[local+14] ^= 1;
    zip[central+16] ^= 1;
    CHECK(rejected());
}

void tied_npz_ids(const Path& dir) {
    const double points[]{0,0,0,119,0,0,0,0,0,119,0,0};
    const int64_t offsets[]{0,2,4};
    auto check_ids = [&](const char* dtype, const auto& ids, const std::string& first, const std::string& second) {
        wf::nn::Npz npz;
        npz.add("points_xyz","<f8",{4,3},points,sizeof points);
        npz.add("offsets","<i8",{3},offsets,sizeof offsets);
        npz.add("chain_ids",dtype,{2},ids.data(),sizeof ids);
        const auto bytes = npz.finish();
        auto file = dir/"ids.npz";
        std::ofstream(file,std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
        auto curves = load_any(file);
        CHECK(curves.at(0).id == first && curves.at(1).id == second);
        if (std::string_view(dtype) == "<u8")
            deflated_ids(file,{reinterpret_cast<const char*>(bytes.data()),bytes.size()});
        auto row = score_labelled(curves,[](const Points& xyz) {
            Values labels;
            for (Vec p : xyz) labels.push_back(p[0] >= 60);
            return labels;
        });
        const auto& worst = row.at("curves_with_most_jumps").array();
        CHECK(worst.size() == 2 && worst[0].str() == std::max(first,second) &&
              worst[1].str() == std::min(first,second));
    };
    check_ids("<i8",std::array<int64_t,2>{1000000,2},"1000000","2");
    check_ids("<u8",std::array<uint64_t,2>{UINT64_MAX,2},"18446744073709551615","2");
    check_ids("<i4",std::array<int32_t,2>{1000000,-2},"1000000","-2");
    check_ids("<f8",std::array{1.0,1.2},"1.0","1.2");
    check_ids("<f8",std::array{2040351.7194709145,-0.0},"2040351.7194709145","-0.0");
    check_ids("<f4",std::array{1.2f,123456789.0f},"1.2","123456790.0");
    check_ids("<f4",std::array{-7729693.5f,1e-4f},"-7729693.5","1e-04");
    check_ids("<f2",std::array<uint16_t,2>{0x3c00,0x3ccd},"1.0","1.2");
    check_ids("<f2",std::array<uint16_t,2>{0x2400,0xa400},"0.01563","-0.01563");
    check_ids("<U1",std::array{U'α',U'β'},"α","β");
}

void write_fits(const Path& dir) {
    wf::nn::Npz npz;
    for (int w : {3,5}) {
        std::string key = w == 3 ? "w003" : "w005";
        auto path = dir/"mesh"/key;
        std::filesystem::create_directories(path);
        std::ofstream(path/"meta.json") << R"({"grid_orientation":{"z_direction_is_top_to_bottom":false}})";
        float grid[3][4][19];
        for (int y = 0; y < 4; ++y) for (int x = 0; x < 19; ++x) {
            grid[0][y][x] = 4*x+(w == 5 ? 2 : 0);
            grid[1][y][x] = 4*y;
            grid[2][y][x] = w == 3 ? 10 : 26;
        }
        npz.add(key,"<f4",{3,4,19},grid,sizeof grid);
        for (int d = 0; d < 3; ++d) {
            TIFF* t = TIFFOpen((path/(std::string(1,"xyz"[d])+".tif")).c_str(),"w");
            CHECK(t);
            TIFFSetField(t,TIFFTAG_IMAGEWIDTH,19);
            TIFFSetField(t,TIFFTAG_IMAGELENGTH,4);
            TIFFSetField(t,TIFFTAG_BITSPERSAMPLE,32);
            TIFFSetField(t,TIFFTAG_SAMPLEFORMAT,SAMPLEFORMAT_IEEEFP);
            TIFFSetField(t,TIFFTAG_PHOTOMETRIC,PHOTOMETRIC_MINISBLACK);
            for (int r = 0; r < 4; ++r) {
                auto& row = grid[d][3-r];
                std::reverse(std::begin(row),std::end(row));
                CHECK(TIFFWriteScanline(t,row,r) == 1);
            }
            TIFFClose(t);
        }
    }
    const auto bytes = npz.finish();
    std::ofstream(dir/"mesh.npz",std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
}

void spiral_checks(const Path& dir) {
    write_fits(dir);
    for (auto path : {dir/"mesh",dir/"mesh.npz"}) {
        auto project = load_fit(path);
        CHECK(project({0,0,18}).time == 3);
        CHECK(project({2,2,10}).time == 3);
        // The farther vertex in Euclidean distance is closer along its normal.
        auto hit = project({0,0,18.05});
        CHECK(hit.time == 5 && std::abs(hit.distance-7.95) < 1e-12);
        CHECK(project({72,12,10}).time == 3+18./19);
        hit = project({-4,0,0});
        CHECK(hit.time == 3 && hit.distance == 10);
        for (Vec p : Points{{-4.0000001,0,10},{0,0,-0.0000001},{100,200,300}}) {
            hit = project(p);
            CHECK(std::isnan(hit.time) && std::isnan(hit.distance));
        }
    }
    auto save = [&](wf::nn::Npz& npz) {
        auto bytes = npz.finish();
        std::ofstream(dir/"extra.npz",std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
        return load_fit(dir/"extra.npz");
    };
    // The four vertices tie at the centre. The pinned SciPy query returns
    // the second column first. The tilted plane also exercises the normal.
    wf::nn::Npz tiny;
    const float square[3][4]{{0,4,0,4},{0,0,4,4},{30,30,30,30}};
    tiny.add("w3","<f4",{3,2,2},square,sizeof square);
    CHECK(save(tiny)({2,2,30}).time == 3.5);
    auto rejects_duplicate = [](auto load) {
        try { load(); }
        catch (const std::invalid_argument& e) { return std::string_view(e.what()) == "duplicate spiral winding 3"; }
        return false;
    };
    const float lower[3][4]{{0,4,0,4},{0,0,4,4},{10,10,10,10}};
    for (bool padded_first : {false,true}) {
        wf::nn::Npz duplicate;
        if (padded_first) duplicate.add("w003","<f4",{3,2,2},square,sizeof square);
        duplicate.add("w3","<f4",{3,2,2},lower,sizeof lower);
        if (!padded_first) duplicate.add("w003","<f4",{3,2,2},square,sizeof square);
        CHECK(rejects_duplicate([&]{ save(duplicate); }));
    }
    std::filesystem::rename(dir/"mesh/w005",dir/"mesh/w3");
    CHECK(rejects_duplicate([&]{ load_fit(dir/"mesh"); }));
    wf::nn::Npz tilted;
    const float slope[3][4]{{0,3,0,3},{0,0,5,5},{30,34,30,34}};
    tilted.add("w1","<f4",{3,2,2},slope,sizeof slope);
    auto off = save(tilted)({-4,0,33});
    CHECK(off.time == 1.5 && std::abs(off.distance-5.000000059604645) < 1e-12);
    wf::nn::Npz coarse;
    float g[3][6][8];
    for (int y = 0; y < 6; ++y) for (int x = 0; x < 8; ++x) {
        g[0][y][x] = 8*x;
        g[1][y][x] = 8*y;
        g[2][y][x] = 30;
    }
    g[1][2][2] = -1;
    g[0][2][3] = NAN;
    g[2][2][4] = 0;
    coarse.add("w7","<f4",{3,6,8},g,sizeof g);
    coarse.add("w6_spliced","<f4",{3,6,8},g,sizeof g);
    auto project = save(coarse);
    CHECK(project({4,0,30}).time == 7+1./16);
    CHECK(std::isnan(project({16,16,30}).time));
    CHECK(std::isnan(project({24,16,30}).time));
    CHECK(std::isnan(project({32,16,30}).time));
    CHECK(project({40,16,30}).time == 7+10./16);
    wf::nn::Npz reverse;
    reverse.add("w4","<f4",{3,6,8},g,sizeof g);
    for (auto& row : g[0]) for (float& x : row) x -= 64;
    reverse.add("w5","<f4",{3,6,8},g,sizeof g);
    project = save(reverse);
    CHECK(project({0,0,30}).time == 4+7./8);
    CHECK(project({-8,0,30}).time == 5);
    wf::nn::Npz empty;
    empty.add("w0_spliced","<f4",{3,6,8},g,sizeof g);
    bool rejected = false;
    try { save(empty); } catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected);
}

void readers(const Path& dir) {
    wf::flow::Array z{{40,8,8},Values(40*8*8)};
    for (size_t i = 0; i < z.data.size(); ++i) z.data[i] = i/64;
    wf::flow::save_array(dir/"z.npy",z);
    auto label = field_label(dir/"z.npy",10);
    CHECK(std::abs(label({{3,3,25}}).at(0)-2.5) < 0.5e-7);
    CHECK(std::isnan(label({{3,3,80}}).at(0)));
    auto w = label({{3,3,25},{3,3,80},{3,3,25.5}});
    CHECK(std::abs(w[0]-2.5) < 0.5e-7 && std::isnan(w[1]) && std::abs(w[2]-2.55) < 0.5e-7);

    const Points pts{{0,0,0},{1,0,0},{2,0,0}};
    sqlite3* db = nullptr;
    CHECK(sqlite3_open((dir/"a.afv").c_str(),&db) == SQLITE_OK);
    CHECK(sqlite3_exec(db,"CREATE TABLE fibers(id INTEGER, family TEXT, point_count INT, annotation TEXT);"
        "CREATE TABLE blocks(id INTEGER, fiber_id INT, first_segment INT, points BLOB);"
        "INSERT INTO fibers VALUES (7,'H',3,'{}');",nullptr,nullptr,nullptr) == SQLITE_OK);
    sqlite3_stmt* stmt = nullptr;
    CHECK(sqlite3_prepare_v2(db,"INSERT INTO blocks VALUES (?1+1,7,?1,?2)",-1,&stmt,nullptr) == SQLITE_OK);
    for (int i = 0; i < 2; ++i) {
        CHECK(sqlite3_bind_int(stmt,1,i) == SQLITE_OK);
        CHECK(sqlite3_bind_blob(stmt,2,pts.data()+i,48,SQLITE_STATIC) == SQLITE_OK);
        CHECK(sqlite3_step(stmt) == SQLITE_DONE);
        CHECK(sqlite3_reset(stmt) == SQLITE_OK);
    }
    CHECK(sqlite3_finalize(stmt) == SQLITE_OK && sqlite3_close(db) == SQLITE_OK);
    auto got = load_any(dir/"a.afv",{2});
    CHECK(got.at(0).family == "H" && got.at(0).xyz == Points({{0,0,0},{2,0,0},{4,0,0}}));
    std::ofstream(dir/"t.json") << R"({"curves":[{"id":"x","family":"V","points_xyz":[[0,0,0],[1,0,0],[2,0,0]]}]})";
    CHECK(load_any(dir/"t.json").at(0).length() == 2);
    std::ofstream bin(dir/"fibres.bin",std::ios::binary);
    bin << "SPZFIBR1";
    const float data[]{0,0,0,1,0,0,2,0,0};
    for (int i = 0; i < 2; ++i) {
        bin.write("\1\3\0\0\0",5);
        bin.write(reinterpret_cast<const char*>(data),sizeof data);
    }
    bin.close();
    got = load_any(dir/"fibres.bin");
    CHECK(got.size() == 2 && got[0].family == "H" && got[1].family == "H" && got[1].xyz == pts);
    for (auto [family,count] : {std::pair{2,2},std::pair{1,0},std::pair{0,1}}) {
        auto path = dir/"invalid.bin";
        std::ofstream invalid(path,std::ios::binary);
        invalid << "SPZFIBR1";
        invalid.put(static_cast<char>(family)).put(static_cast<char>(count)).write("\0\0\0",3);
        invalid.write(reinterpret_cast<const char*>(data),12*count);
        invalid.close();
        bool rejected = false;
        try { load_any(path); }
        catch (const std::invalid_argument&) { rejected = true; }
        CHECK(rejected);
    }
    tied_npz_ids(dir);
    metadata_headers(dir);
    wf::nn::Npz npz;
    const int64_t offsets[]{0,3};
    const char32_t chain[]{U'α',U'1'}, family[]{U'V'};
    npz.add("points_xyz","<f4",{3,3},data,sizeof data);
    npz.add("offsets","<i8",{2},offsets,sizeof offsets);
    npz.add("chain_ids","<U2",{1},chain,sizeof chain);
    npz.add("family","<U1",{1},family,sizeof family);
    const auto archive = npz.finish();
    std::ofstream(dir/"traces.npz",std::ios::binary).write(reinterpret_cast<const char*>(archive.data()),archive.size());
    got = load_any(dir/"traces.npz");
    CHECK(got.size() == 1 && got[0].id == "α1" && got[0].family == "V" && got[0].xyz == pts);
    std::filesystem::create_directory(dir/"eval");
    std::ofstream eval(dir/"eval/f.json");
    eval << R"({"control_points":[],"line_points":[)";
    for (int i = 0; i < 20; ++i) eval << (i ? "," : "") << "[" << i << ",0,0]";
    eval << "]}";
    eval.close();
    CHECK(load_any(dir/"eval").at(0).xyz.at(0)[0] == -0.375);
    auto transformed = load_any(dir/"eval",{2,{1,2,3}});
    CHECK(transformed.size() == 1 && transformed.front().xyz.size() == 20);
    CHECK(transformed.front().xyz.front() == Vec({0.25,1.25,2.25}));
    CHECK(transformed.front().xyz.back() == Vec({9.75,1.25,2.25}));
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--write-fits") {
            write_fits(argv[2]);
            return 0;
        }
        Fixture f;
        sheet_checks(f);
        curved_sheets();
        reference_checks(f);
        reference_limits();
        report_checks(f);
        auto dir = Path("fibre-quality-"+std::to_string(getpid()));
        CHECK(std::filesystem::create_directory(dir));
        readers(dir);
        spiral_checks(dir);
        std::filesystem::remove_all(dir);
        std::cout << "Fibre quality: sheet, reference, report and reader checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
