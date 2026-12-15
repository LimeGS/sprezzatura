#include "wf/afv.hpp"
#include "wf/arrays.hpp"
#include "wf/sweeps.hpp"
#include "wf/stream_verify.hpp"

#include <bit>
#include <chrono>
#include <cmath>
#include "afv_fixture.hpp"

namespace {
constexpr Shape shape{8,8,24};
constexpr Geometry grid{{100,200,300},{9,9,9}};

void expect_row(const Constraints& c, Index row, Index start) {
    for (Index k = 0; k < 16; ++k) {
        auto i = row * 16 + k;
        auto expected = k == 0 ? 1 : k == 8 ? -1 : 0;
        check(c.coefficients.data.at(i) == expected, "wrong integral constraint");
        if (expected) check(c.nodes.data.at(i) == start + k/8, "wrong endpoint node");
    }
}

// Cross a 65,536-row batch boundary, including a final partial page.
// Alternate Y to detect misplaced segments even when page sizes agree.
void page_capacity(const Fixture& f) {
    f.make(true);
    f.exec(R"(
        DELETE FROM blocks;
        DELETE FROM fibers;
        WITH RECURSIVE ids(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM ids WHERE i<4097)
            INSERT INTO fibers SELECT i,2,'{}' FROM ids;
        INSERT INTO blocks SELECT id,id,0,CASE WHEN id%2=1 THEN )" +
        Fixture::blob({{1,2,3},{17,2,3}}) + " ELSE " +
        Fixture::blob({{1,4,3},{17,4,3}}) + R"( END FROM fibers;
        UPDATE metadata SET value='4097' WHERE key IN ('fiber_count','block_count');
        UPDATE metadata SET value='8194' WHERE key='point_count';)");
    Index total=0;
    afv_pages(f.path,shape,grid,3,{},[&](Constraints&& page) {
        const auto n=page.weights.data.size();
        check(n==(total<65536 ? 4096 : 16),"wrong AFV page size");
        for (Index i=0;i<n;++i,++total) {
            const Index y=(total/16)%2 ? 4 : 2;
            expect_row(page,i,(3*8+y)*24+1+total%16);
            check(page.weights.data[i]==3,"wrong AFV page weight");
        }
    });
    check(total==65552,"lost AFV page tail");

    // A single edge can exceed the batch budget. Its queued predecessor
    // must still be first, and the edge must retain one interpolation grid.
    f.make(true);
    constexpr double step=1./8192;
    f.exec("UPDATE blocks SET points="+Fixture::blob({{1,2,3},{1+step,2,3}})+" WHERE id=1;"
           "UPDATE blocks SET points="+Fixture::blob({{1+step,2,3},{17+step,2,3}})+" WHERE id=2;");
    total=0;
    constexpr Index width=150000;
    afv_pages(f.path,{8,8,width},{{100,200,300},{9*step,9,9}},3,{},[&](Constraints&& page) {
        const auto n=page.weights.data.size();
        check(n==(total<131072 ? 4096 : 1),"wrong long-edge page size");
        for (Index i=0;i<n;++i,++total) expect_row(page,i,(3*8+2)*width+8192+total);
    });
    check(total==131073,"lost long-edge rows");
}

void long_pairs(const Fixture& f) {
    f.make(true);
    AfvOptions o;
    o.lags_um={18,36};
    o.long_weight=7;
    const auto rows=afv_constraints(f.path,shape,grid,3,o);
    check(rows.weights.data==std::vector<double>{3,3,3,3,7,7,7,7},"AFV lag weights/count");
    // A caller that compares the AFV digest itself receives the same rows.
    AfvOptions confirmed=o;
    confirmed.caller_confirms=true;
    const auto same=afv_constraints(f.path,shape,grid,3,confirmed);
    check(same.nodes.data==rows.nodes.data && same.coefficients.data==rows.coefficients.data &&
          same.weights.data==rows.weights.data && same.targets.data==rows.targets.data,
          "caller confirmation changed the AFV rows");
    Index base=(3*8+2)*24+1;
    for (Index i=0;i<4;++i) {
        expect_row(rows,i,base+i);
        Index k=(i+4)*16, start=base+(i==3 ? 0 : i);
        check(rows.nodes.data[k]==start && rows.nodes.data[k+8]==start+(i==3 ? 4 : 2) &&
              rows.coefficients.data[k]==1 && rows.coefficients.data[k+8]==-1,
              "AFV lag or order");
    }
    o.max_pairs=7;
    reject([&]{afv_constraints(f.path,shape,grid,3,o);});
    o.max_pairs=8;
    o.support_at=[&](Shape p){return p[2]!=3;};
    check(afv_constraints(f.path,shape,grid,3,o).weights.data==std::vector<double>{3,3},
          "AFV long pair crossed an unsupported cell");
    o.support_at={};
    o.lags_um={0};
    reject([&]{afv_constraints(f.path,shape,grid,3,o);});
    o.lags_um={36};
    f.exec("UPDATE blocks SET points="+Fixture::blob({{3,2,3},{1,2,3}})+" WHERE id=2");
    check(afv_constraints(f.path,shape,grid,3,o).weights.data.size()==4,"short chord accepted");
    f.make(true);
    f.exec("UPDATE blocks SET points="+Fixture::blob({{3,2,3},{3,4,3}})+" WHERE id=2");
    o.lags_um={22.5};
    const auto bend=afv_constraints(f.path,shape,grid,3,o);
    check(bend.weights.data.size()==6,"bent fibre count");
    auto endpoint=[&](Index start,double sign) {
        Vec p{};
        for (Index k=start;k<start+8;++k) {
            auto node=Index(bend.nodes.data[k]);
            for (Index j=0;j<3;++j) {
                p[j]+=sign*bend.coefficients.data[k]*(node%shape[2-j]);
                node/=shape[2-j];
            }
        }
        return p;
    };
    check(endpoint(72,-1)==Vec{3,2.5,3} && endpoint(80,1)==Vec{2.25,2,3} &&
          endpoint(88,-1)==Vec{3,3.75,3},"arc interpolation or stride");
    f.single_edge({1,2,3},{5,2,3});
    o.max_pairs=8192;
    o.lags_um={18};
    const Geometry fine{{100,200,300},{9./1024,9,9}};
    Index total=0;
    afv_pages(f.path,{8,8,8192},fine,3,o,[&](Constraints&& c) {
        auto n=c.weights.data.size();
        check(n==(total==0 ? 4096 : 3) && c.nodes.shape==std::vector<Index>{n,16} &&
              c.weights.data.front()==(total ? 7 : 3),"invalid AFV page");
        total+=n;
    });
    check(total==4099,"incomplete AFV pages");

    // Frozen from winding_field.long_pairs.chain_pairs and Core's
    // constraint_stencils. Interpolating the distance ratio first loses bits.
    f.make();
    f.single_edge({0,1,2},{2.75,2.75,1});
    std::ofstream(f.frame)<<
        R"({"source":"scan","origin_xyz_um":[10,-2,4],"spacing_xyz_um":[1,2,0.5]})";
    o.geometry_path=f.frame;
    o.lags_um={1};
    const auto angled=afv_constraints(f.path,{4,5,7},{{10,-2,4},{1,2,.5}},2,o);
    const auto j=(9+4)*16+8; // Nine short rows, then the pair from 2 to 3 μm.
    check(angled.nodes.data.at(j)==50 && angled.coefficients.data.at(j)==-0x1.6720c6e1d9e50p-4,
          "AFV long-pair interpolation order");
    f.single_edge({0,1,2},{2.5625,1,2});
    const auto axis=afv_constraints(f.path,{4,5,7},{{10,-2,4},{1,2,.5}},2,{f.frame});
    check(axis.coefficients.data.at(4*16+8)==-0x1.baaaaaaaaaaa0p-1,
          "AFV stationary-axis interpolation order");
}

void paged_solve(const Fixture& f) {
    f.make(true);
    auto doc=parse_json(R"({"schema":"sprezzatura-native-v1","frame":"test","calibration":"linear",
      "sheet_step":1,"grid":{"origin_xyz":[100,218,327],"spacing_xyz":[9,9,9],"shape_zyx":[2,2,8]},
      "observations":{"target":"g.npy","weights":"w.npy","observed":"m.npy"},
      "reference":"zero.npy","reference_weight":"w.npy",
      "fibres":{"afv":"sample ?#%23.afv","weight":3,"lags_um":[18,36],"long_weight":7}})").object();
    Array target{{2,2,8,3},std::vector<double>(96)};
    for (Index i=0;i<32;++i) target.data[i*3]=1;
    save_array(f.folder/"g.npy",target);
    Array mask{{2,2,8},std::vector<double>(32,1)};
    save_array(f.folder/"w.npy",mask);
    save_array(f.folder/"m.npy",mask,"|b1");
    save_array(f.folder/"zero.npy",{{2,2,8},std::vector<double>(32)});
    auto resident=read_recipe(Json(doc),f.folder);
    auto obs=observe(resident);
    auto rows=constraints_for(resident,obs.mask);
    check(rows.weights.data==std::vector<double>{3,3,3,3,7,7,7,7},"AFV resident recipe");
    doc["solver"]=parse_json(R"({"method":"schwarz","chunk":2,"rtol":1e-10,"maxiter":300})");
    auto file=f.folder/"grid.json";
    std::ofstream(file)<<Json(doc).dump();
    RunOptions o;
    o.binary_sha256=std::string(64,'a');
    o.output=f.folder/"scroll";
    auto run=[&]{return parse_json(scroll_solve(file,o));};
    o.iterations=1;
    auto early=run();
    check(early.at("stencil_rows").size_value()==8,"AFV missing paged rows");
    auto field=load_array(o.output/early.at("field").str());
    const auto residual=verify_field(obs,resident.geometry,field,resident.solver,rows);
    check(std::abs(residual.residual-early.at("residual").number())<1e-10,"AFV global residual");
    o.iterations.reset();
    auto end=run();
    check(end.at("global_converged").boolean() && end.dump()==run().dump(),"AFV restart");
    field=load_array(o.output/end.at("field").str());
    auto oracle=solve(obs,resident.geometry,SolveOptions{.rtol=1e-12},rows);
    check(oracle.converged,"AFV oracle convergence");
    for (Index i=0;i<32;++i)
        check(std::abs(field.data[i]-oracle.field.data[i])<1e-8,"AFV resident and paged fields differ");
    const auto prep=f.folder/"prepare/data",saved=f.folder/"field/data";
    std::filesystem::create_directories(prep);
    std::filesystem::create_directories(saved);
    save_array(prep/"target.npy",obs.target);
    save_array(prep/"weights.npy",obs.weights);
    save_array(prep/"observed.npy",obs.mask,"|b1");
    save_array(saved/"observed.npy",obs.mask,"|b1");
    save_array(saved/"field.npy",field);
    auto audit=parse_json(verify_streamed(resident,f.folder,1));
    check(std::abs(audit.at("residual").number()-end.at("residual").number())<1e-10,
          "AFV streamed audit");
    auto solver=doc.at("solver").object();
    solver["spill_rows"]=Json(true);
    doc["solver"]=Json(solver);
    std::ofstream(file)<<Json(doc).dump();
    o.output=f.folder/"replay";
    const auto replay=run();
    check(replay.at("spill_rows").boolean() &&
          replay.at("field_sha256").str()==end.at("field_sha256").str() &&
          replay.at("residual").number()==end.at("residual").number(),"AFV row replay");
    mask.data[3]=0;
    std::filesystem::remove(f.folder/"m.npy");
    save_array(f.folder/"m.npy",mask,"|b1");
    o.output=f.folder/"masked";
    o.iterations=1;
    check(run().at("stencil_rows").size_value()==2,"paged AFV crossed a support gap");
}

void chain_selection(const Fixture& f) {
    f.make(true);
    auto read = [&](const std::string& family, Index limit=1) {
        return read_fibre_chains(f.path,{},family,limit,42);
    };
    auto chains=read("H");
    check(chains.size()==1 && chains.front().id==7 && chains.front().family.empty() &&
          chains.front().points==std::vector<Vec>{{109,218,327},{127,218,327},{145,218,327}},
          "wrong AFV physical coordinates or duplicate block endpoint");
    check(read("HV").empty(), "unclassified chain in HV sample");
    f.exec(R"(UPDATE fibers SET annotation='{"hv_classification":{"manual_tag":"V"}}')");
    check(read("H").empty() && read("HV").at(0).family=="V", "manual family lost");
    f.exec("ALTER TABLE fibers ADD COLUMN family TEXT; UPDATE fibers SET family='H'");
    check(read("V").empty() && read("H").at(0).family=="H", "column precedence");
    f.exec("UPDATE fibers SET family=''");
    check(read("H").empty() && read("V").empty() && read("all").size()==1, "empty family");
    f.exec("UPDATE blocks SET first_segment=4 WHERE id=2");
    reject([&] { read("V"); });
    reject([&] { read("invalid"); });
    reject([&] { read("all",0); });

    // Golden sorted ranks from default_rng(42).choice(..., replace=False).
    for (Index n : {11,10001}) {
        f.make(true);
        f.exec("DELETE FROM fibers; DELETE FROM blocks; WITH RECURSIVE seq(i) AS "
               "(SELECT 0 UNION ALL SELECT i+1 FROM seq WHERE i+1<"+std::to_string(n)+") "
               "INSERT INTO fibers SELECT i+10,2,'{}' FROM seq;"
               "INSERT INTO blocks SELECT id,id,0,"+Fixture::blob({{1,2,3},{3,2,3}})+" FROM fibers;"
               "UPDATE metadata SET value='"+std::to_string(n)+"' WHERE key IN ('fiber_count','block_count');"
               "UPDATE metadata SET value='"+std::to_string(n*2)+"' WHERE key='point_count';");
        auto sample=read("all",n==11?4:800);
        std::vector<Index> ranks;
        Index sum=0;
        for (const auto& c:sample) { ranks.push_back(c.id-10); sum+=ranks.back(); }
        if (n==11) check(ranks==std::vector<Index>{0,4,6,9}, "sparse chain sample");
        else check(ranks.size()==800 && sum==4035083 && ranks.front()==45 && ranks.back()==9994,
                   "dense chain sample");
    }
}

void basic(const Fixture& f) {
    f.make();
    AfvOptions options{f.frame, "https://scan.s3.amazonaws.com/data%20set/"};
    auto explicit_frame = afv_constraints(f.path, shape, grid, 3, options);
    f.make(true);
    auto c = afv_constraints(f.path, shape, grid, 3);
    check(c.nodes.data == explicit_frame.nodes.data &&
          c.coefficients.data == explicit_frame.coefficients.data, "calibration mismatch");
    check(c.nodes.shape == std::vector<Index>{4,16} &&
          c.nodes.shape == c.coefficients.shape && c.nodes.data.size() == 64, "bad row shape");
    check(c.weights.data == std::vector<double>(4, 3) && c.targets.data == std::vector<double>(4) &&
          c.groups.data == std::vector<double>(4, -1), "bad row settings");
    for (Index i = 0; i < 4; ++i) expect_row(c, i, (3*8+2)*24+1+i);
    options.max_pairs = 4;
    check(afv_constraints(f.path, shape, grid, 3, options).nodes.data == c.nodes.data,
          "compatible duplicate descriptor failed");
    options.max_pairs = 3;
    reject([&]{ afv_constraints(f.path, shape, grid, 3, options); });
    check(!std::filesystem::exists(f.path.string() + "-journal"), "AFV import wrote a journal");
}

void fractional(const Fixture& f) {
    f.make();
    f.single_edge({0.5,2.25,3.5},{2.5,2.25,3.5});
    std::ofstream(f.frame) <<
        R"({"source":"scan","origin_xyz_um":[100,200,300],"spacing_xyz_um":[2,3,1]})";
    auto c = afv_constraints(f.path, shape, {grid.origin,{2,3,1}}, 1.5, {f.frame});
    check(c.nodes.shape == std::vector<Index>{4,16}, "anisotropic sampling changed");
    for (Index r = 0; r < 4; ++r) {
        for (Index end = 0; end < 2; ++end) {
            Vec moment{};
            double mass = 0;
            for (Index k = 0; k < 8; ++k) {
                Index i = r*16 + end*8 + k, id = Index(c.nodes.data.at(i));
                auto weight = (end ? -1 : 1)*c.coefficients.data.at(i);
                check(weight >= 0, "wrong stencil orientation");
                mass += weight;
                moment[0] += (id % 24) * weight;
                moment[1] += (id / 24 % 8) * weight;
                moment[2] += (id / 192) * weight;
            }
            check(mass == 1 && moment == Vec{0.5*(1+r+end),2.25,3.5},
                  "trilinear physical interpolation changed");
        }
    }
}

void clipping(const Fixture& f) {
    f.make();
    f.single_edge({0,2,3},{50,2,3});
    std::ofstream(f.frame) <<
        R"({"source":"scan","origin_xyz_um":[10,200,300],"spacing_xyz_um":[9,9,9]})";
    Array support{{8,8,24}, std::vector<double>(8*8*24,1)};
    auto base = (3*8+2)*24;
    support.data[base + 12] = 0;
    AfvOptions options{f.frame,"scan",&support};
    auto c = afv_constraints(f.path, shape, grid, 2, options);
    check(c.nodes.shape == std::vector<Index>{21,16}, "gap bridged or clipped incorrectly");
    for (Index r = 0; r < 21; ++r) {
        double x = 0;
        for (Index k = 0; k < 16; ++k) {
            auto i = r*16+k, id = Index(c.nodes.data.at(i));
            if (!c.coefficients.data.at(i)) continue;
            check(id == base + r + (r >= 11 ? 2 : 0) + k/8, "pair crosses support hole");
            x += c.coefficients.data[i]*(id%24);
        }
        check(x == -1, "incorrect clipped orientation");
    }
    f.single_edge({50,2.25,3},{0,2.25,3});
    auto reverse = afv_constraints(f.path, shape, grid, 2, options);
    check(reverse.nodes.shape == c.nodes.shape, "fractional or reverse clipping changed");
    support.data[base+12] = 1;
    support.data[base+24+12] = 0;
    check(afv_constraints(f.path, shape, grid, 2, options).nodes.shape == c.nodes.shape,
          "nonzero trilinear corner ignored");
    support.data.assign(support.data.size(), 0);
    check(afv_constraints(f.path, shape, grid, 2, options).nodes.data.empty(), "empty mask ignored");
    support.data[0] = 0.1;
    reject([&]{ afv_constraints(f.path, shape, grid, 2, options); });
    f.single_edge({1,2,3},{1,2,3});
    check(afv_constraints(f.path, shape, grid, 2, {f.frame}).nodes.data.empty(), "zero edge kept");
}

void winding_cuts(const Fixture& f) {
    f.make(true);
    Array p{{2,2,5}, std::vector<double>(20,1)};
    Array phase{{2,2,5}, std::vector<double>(20,0)};
    Array weak{{2,2,5}, std::vector<double>(20,0.1)};
    Array embedding{{2,2,5,2}, std::vector<double>(40,0)};
    // The second prediction wins the minimum-feather comparison.
    AfvTile tiles[]{{p,weak,{3,2,1},nullptr,&weak},{p,phase,{3,2,1},&embedding}};
    AfvOptions options;
    options.winding = tiles;
    Index cuts = 0;
    options.cuts = &cuts;
    auto rows = [&]{ return afv_constraints(f.path, shape, grid, 1, options).weights.data.size(); };
    phase.data[2] = 0.6;
    phase.data[4] = 0.7;
    check(rows() == 2 && cuts == 1, "phase jump ignored");
    options.lags_um={36};
    check(rows()==2 && cuts==1,"long pair crossed phase cut or cut counted twice");
    options.lags_um.clear();
    phase.data[2] = 0.3;
    phase.data[4] = 0.3;
    check(rows() == 4 && !cuts, "zero embedding triggered a cut");
    embedding.data[0] = 2;
    embedding.data[4] = -8;
    check(rows() == 2 && cuts == 1, "embedding jump ignored");
    tiles[1].embedding = nullptr;
    tiles[1].embedding_at = [&](Index i) {
        return std::vector<double>{embedding.data.at(2*i),embedding.data.at(2*i+1)};
    };
    check(rows() == 2 && cuts == 1, "sampled embedding jump ignored");
    tiles[1].embedding_at = {};
    tiles[1].embedding = &embedding;
    p.data[0] = 0.29;
    check(rows() == 4 && !cuts, "low-probability endpoint triggered a cut");
    options.cut_phase_turns = 0;
    cuts = 17;
    reject(rows);
    check(cuts == 17, "partial audit published on failure");
    options.cut_phase_turns = 1;
    options.cut_min_cosine = -2;
    reject(rows);
    options.cut_min_cosine = 0.25;
    embedding.shape[3] = 3;
    reject(rows);
}

// A horizontal fibre penalizes four successive one-turn rises. Confirm that
// the resident solver consumes its stencils and independently verify the fit.
void solve_with_fibre(const Fixture& f) {
    f.make(true);
    auto c = afv_constraints(f.path, shape, grid, 3);
    Observations o;
    o.weights = o.mask = {{8,8,24},std::vector<double>(8*8*24,1)};
    o.target.shape = {8,8,24,3};
    for (Index i = 0; i < o.weights.data.size(); ++i)
        o.target.data.insert(o.target.data.end(), {1./9,0,0});
    auto s = solve(o, grid, {.rtol=1e-10}, c);
    check(s.converged && verify_field(o,grid,s.field,1e-9,c).converged,
          "solver rejected AFV constraints");
    constexpr auto base = (3*8+2)*24;
    auto rise = s.field.data.at(base+5)-s.field.data.at(base+1);
    check(rise > 0 && rise < 3.9, "fibre did not constrain the field");
}

void bad_inputs(const Fixture& f) {
    f.make();
    auto read = [&]{ afv_constraints(f.path, shape, grid); };
    reject(read); // absent descriptor and no embedded calibration
    reject([&]{ afv_constraints(f.path, shape, grid, 1, {f.frame, "other-source"}); });
    f.make(true);
    std::ofstream(f.frame) <<
        R"({"source":"s3://scan/data set","origin_xyz_um":[1,2,3],"spacing_xyz_um":[9,9,9]})";
    reject([&]{ afv_constraints(f.path, shape, grid, 1, {f.frame}); });
    reject([&]{ afv_constraints(f.path, {1,8,24}, grid); });
    reject([&]{ afv_constraints(f.path, shape, {{},{1,0,1}}); });
    reject([&]{ afv_constraints(f.path, shape, grid, NAN); });
    reject([&]{ afv_constraints(Path(f.path.string() + char(0) + "suffix"), shape, grid); });
    reject([&]{ afv_constraints(f.path, shape, grid, -1); });
    for (const auto* suffix : {"-wal", "-journal"}) {
        Path path = f.path.string() + suffix;
        std::ofstream(path) << "pending";
        reject(read);
        std::filesystem::remove(path);
    }
    for (const auto* sql : {
        "PRAGMA user_version=2",
        "PRAGMA application_id=0",
        "UPDATE metadata SET value='false' WHERE key='complete'",
        "UPDATE metadata SET value='1' WHERE key='block_count'",
        "UPDATE metadata SET value='4' WHERE key='point_count'",
        "UPDATE metadata SET value='2' WHERE key='fiber_count'",
        "UPDATE metadata SET value=replace(value,'8,8,24','8,8,25') WHERE key='root'",
        "UPDATE metadata SET value=replace(value,'XYZ','ZYX') WHERE key='root'",
        "UPDATE metadata SET value='{}' WHERE key='frame'",
        "UPDATE fibers SET annotation='not-json'",
        "UPDATE fibers SET point_count=4",
        "UPDATE blocks SET fiber_id=99 WHERE id=2",
        "UPDATE blocks SET first_segment=2 WHERE id=2",
        "UPDATE blocks SET points=X'00' WHERE id=2",
        "UPDATE blocks SET points=zeroblob(6192) WHERE id=2",
        "ALTER TABLE blocks RENAME TO old; CREATE VIEW blocks AS SELECT * FROM old",
        "DROP TABLE blocks"
    }) {
        f.make(true);
        f.exec(sql);
        reject(read);
    }
    f.make(true);
    f.exec("UPDATE blocks SET points=" + Fixture::blob({{4,2,3},{5,2,3}}) + " WHERE id=2");
    reject(read);
    f.single_edge({0,0,0},{NAN,0,0});
    reject(read);
    std::ofstream(f.path, std::ios::binary) << "invalid database";
    reject(read);
}
} // namespace

int main(int argc,char** argv) {
    Fixture f;
    page_capacity(f);
    if (argc==2 && std::string_view(argv[1])=="--pages") return 0;
    chain_selection(f);
    long_pairs(f);
    paged_solve(f);
    basic(f);
    fractional(f);
    clipping(f);
    winding_cuts(f);
    solve_with_fibre(f);
    bad_inputs(f);
    std::cout << "AFV geometry, support, trilinear rows and rejection fixtures passed\n";
}
