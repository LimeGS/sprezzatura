// SPDX-License-Identifier: Apache-2.0
#include "../native/trace_metrics.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace f9trace;
using wf::flow::Json;

void check(bool ok, const char* key) {
    if (!ok) throw std::runtime_error(key);
}
void expect(const Json& report, const char* key, double target) {
    check(std::abs(report.at(key).number() - target) < 1e-7, key);
}
void cases() {
    const Curve v{1, 1, {{0,0,0},{10,0,0}}};
    const Curve h{2, 2, {{10,0,0},{10,10,0}}};
    const Curve unknown{255, 3, {{15,5,0},{16,5,0}}};
    Curve reversed = v;
    std::reverse(reversed.points.begin(), reversed.points.end());
    const Seams seams{{{5.25},{2.25,6.25},{}}};
    const auto perfect = score({v,h,unknown},{reversed,h,v},2.,seams);
    const auto& all = perfect.at("all");
    expect(all,"truth_runs",2);
    expect(all,"truth_length_um",180);
    expect(all,"predicted_length_um",270);
    expect(all,"skeleton_recall",1);
    expect(all,"longest_fraction",1);
    expect(all,"fragments",2);
    expect(all,"fragmentation_rate",0);
    expect(all,"seam_crossings",3);
    expect(all,"seam_continuity",1);
    expect(all,"distance_um",0);
    expect(all,"axial_deg",0);
    check(all.at("cldice").is_null(),"clDice needs dense masks");
    expect(perfect,"excluded_ambiguous_runs",1);
    expect(perfect.at("v"),"predicted_paths",2);

    const auto empty = score({v},{},2.,seams).at("all");
    expect(empty,"skeleton_recall",0);
    expect(empty,"longest_fraction",0);
    expect(empty,"seam_continuity",0);
    expect(empty,"capped_distance_um",36);
    for (const char* key : {"fragmentation_rate","distance_um","axial_deg","merge_evidence_rate"})
        check(empty.at(key).is_null(),key);
    const auto wrong = score({v},{{2,11,v.points}},2.,seams);
    expect(wrong.at("all"),"skeleton_recall",0);
    check(wrong.at("h").at("skeleton_recall").is_null(),"family without support");

    const Curve a{1, 1, {{0,0,0},{4,0,0}}}, b{1, 1, {{6,0,0},{10,0,0}}};
    const auto pieces = score({v},{a,b},.51,seams).at("all");
    expect(pieces,"skeleton_recall",.9);
    expect(pieces,"longest_fraction",.45);
    expect(pieces,"fragmentation_rate",1);
    expect(pieces,"fragments",2);
    expect(pieces,"seam_continuity",0);
    const auto offset = score({v},{{1,1,{{0,3,0},{10,3,0}}}},2.).at("all");
    expect(offset,"distance_um",27);
    expect(offset,"skeleton_recall",0);
    expect(offset,"observed_chamfer_um",27);

    const Curve joint{1,8,{{0,0,0},{10,0,0},{10,10,0}}};
    expect(score({v,h},{joint},2.).at("all"),"merge_evidence_paths",1);
    Curve split=h;
    split.parent=v.parent;
    expect(score({v,split},{joint},2.).at("all"),"merge_evidence_paths",0);
    split=h;
    split.family=v.family;
    expect(score({v,split},{joint},2.).at("all"),"merge_evidence_paths",0);
    expect(score({v,h},{v},2.).at("all"),"merge_evidence_paths",0);
    const auto orthogonal = score({v},{{1,1,{{5,-10,0},{5,10,0}}}},2.).at("all");
    expect(orthogonal,"axial_deg",90);
    expect(orthogonal,"longest_fraction",0);

    // Separate predictions that stop on the two sides of the same cut
    // can give perfect presence while breaking the path.
    const Curve left{1,1,{{0,0,0},{5,0,0}}}, right{1,2,{{5,0,0},{10,0,0}}};
    const Seams centre{{{5.},{},{}}};
    const auto broken=score({v},{left,right},.1,centre).at("all");
    expect(broken,"skeleton_recall",1);
    expect(broken,"longest_fraction",.5);
    expect(broken,"fragmentation_rate",1);
    expect(broken,"seam_continuity",0);
    Curve bent{1,1,{{0,0,0},{5,0,0},{5,0,0},{10,0,0}}};
    expect(score({bent},{bent},.1,centre).at("v"),"seam_continuity",1);
    bent.points.back()={0,0,0};
    expect(score({v},{bent},.1,centre).at("v"),"seam_continuity",0);

    // A detour on one path can jump to a distant arclength at a self-contact.
    Curve detour{1,1,{{0,0,0},{5,0,0},{5,10,0},{5,0,0},{10,0,0}}};
    expect(score({v},{detour},.1).at("v"),"fragments",2);
    const Curve miss{1,1,{{0,20,0},{10,20,0}}};
    const auto mixture=score({v,miss},{v},2.).at("all");
    expect(mixture,"distance_um",90);
    expect(mixture,"capped_distance_um",18);
    expect(mixture,"skeleton_recall",.5);
    expect(mixture,"longest_fraction",.5);
    expect(mixture,"observed_centerline_f1",2./3.);
    expect(mixture,"observed_chamfer_um",45.);
    expect(mixture,"reverse_distance_um",0);
    expect(mixture,"predicted_near_truth_um",90);
    const auto extra=score({v},{v,miss},2.).at("all");
    expect(extra,"reverse_distance_um",90);
    expect(extra,"predicted_near_truth_um",90);
    expect(extra,"observed_chamfer_um",45.);
    expect(extra,"observed_centerline_f1",2./3.);

    // Force the spatial index beyond a leaf. Long edges may have both
    // endpoints far away from the closest projected point.
    std::vector<Curve> lines{Curve{1,1,{{-100,1,0},{100,1,0}}}};
    for (int i=0; i<100; ++i) {
        const double y=20.+i;
        lines.push_back(Curve{1,i,{{0,y,0},{10,y,0}}});
    }
    for (int order=0; order<2; ++order) {
        const auto projection=score({v},lines,1.).at("v");
        expect(projection,"distance_um",9);
        expect(projection,"skeleton_recall",1);
        expect(projection,"longest_fraction",1);
        std::reverse(lines.begin(),lines.end());
    }
    Curve bad = h;
    bad.points.front().x=std::numeric_limits<double>::quiet_NaN();
    bool rejected=false;
    try { (void)score({v},{bad},1.); } catch (const std::invalid_argument&) { rejected=true; }
    check(rejected,"bad coordinate");
    check(wf::flow::parse_json(perfect.dump()).is_object(),"serializable");
}
} // namespace

int main() try {
    cases();
    std::cout << "trace_metrics passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
