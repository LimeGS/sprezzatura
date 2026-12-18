#include "drivers.hpp"
#include <chrono>
#include <fcntl.h>
#include <iostream>
#include <sys/file.h>
#include <unistd.h>

namespace quant {
namespace {
struct Lock {
    int fd;
    explicit Lock(const Path& path) {
        fs::create_directories(path);
        fd = open(path.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC);
        if (fd < 0 || flock(fd,LOCK_EX|LOCK_NB)) {
            if (fd >= 0) close(fd);
            throw std::runtime_error("cannot lock study directory");
        }
    }
    ~Lock() { close(fd); }
};
double median(const Json& timing,size_t count) {
    auto values = timing.at("forward_ms").get<std::vector<double>>();
    require(values.size() == count && std::all_of(values.begin(),values.end(),positive),"invalid BF16 timings");
    if (count > 1) values.erase(values.begin());
    return quantile(values,.5);
}
bool acceptable(const Json& score,const Json& policy,double limit) {
    if (score.value("unsupported",false)) return false;
    if (policy.is_null()) return score.at("passed").get<bool>();
    auto stats = audit(policy,score.at("windows"));
    return stats.at("false_negatives") == 0 && stats.at("accepted_count") > 0 && stats.at("fallback_fraction") <= limit;
}
Json raw_profile(Json profile) {
    profile["reference_border"] = 0;
    profile["protect_phase"] = false;
    return profile;
}
void aggregate(Json& score) {
    const auto& rows = score.at("windows");
    require(!rows.empty(),"empty evaluation split");
    bool ok = true;
    double penalty = 0;
    for (const auto& row : rows) {
        double p = row.at("penalty");
        require(p >= 0 && std::isfinite(p),"invalid penalty");
        penalty = std::max(penalty,p);
        ok &= row.at("passed").get<bool>();
    }
    score["passed"] = ok;
    score["penalty"] = penalty;
}

struct Study {
    const Args& a;
    Path root;
    Lock lock;
    std::string scale,objective;
    Cube cube;
    int rim,power,budget;
    double max_retry;
    bool phase,dual,packed;
    Files sources;
    Json pins,info,cal,plans = Json::object(),settings = network_settings(),surface = Json::object();
    std::map<std::string,Json> windows,adapters;
    Files inputs;
    std::map<std::string,std::unique_ptr<Mapping>> refs;

    Study(const Args& args,const Path& executable)
        : a(args),root(fs::absolute(a.at("output"))),lock(root),scale(a.get("surface-input","scaled")),
          objective(a.get("objective","balanced")),
          cube{a.at("model"),0,a.number("border",8),a.get("worker",(Path(a.at("binary")).parent_path()/"sprezzatura-nn").string()),
               a.get("device","cpu")},rim(a.number("reference-border",0)),power(a.number("overlap-power",1)),
          budget(a.number("budget",32)),max_retry(a.number("max-retry",.25)),phase(a.has("protect-phase")),
          dual(rim || phase),packed(a.has("accelerate")) {
        if (a.positional.front() == "validate") require(fs::is_regular_file(root/"candidate.json"),"optimize before validation");
        schema_for(scale);
        const bool qual = cube.model == "qual";
        require(!qual || scale == "scaled","raw surface input is only available for Winding");
        require(std::set<std::string>{"quality","memory","balanced","throughput","experimental","speed-quality"}.contains(objective),
                "invalid objective");
        require(!packed || cube.device.starts_with("cuda:"),"accelerated mode requires CUDA");
        require(budget > 0 && a.number("sensitivity-budget",0) >= 0 && max_retry >= 0 && max_retry <= 1,"invalid budget");
        require(power == 1 || (power == 2 && !a.has("adaptive")),"adaptive retries require the original overlap weights");
        require(!dual || objective == "quality" || objective == "experimental","two full forwards require quality or experimental");
        require(!qual || !(dual || a.has("distill") || a.has("reconstruction-plan") || power != 1),"only Winding supports corrections");
        require(a.has("coordinator") == a.has("reconstruction-plan"),"supply both coordinator and reconstruction plan");
        settings.erase(scale_key);
        settings.erase(profile_key);
        if (!qual) settings[scale_key] = surface["surface_input"] = scale;
        sources["offline"] = executable;
        for (auto key : {"binary","checkpoint","dataset","coordinator","reconstruction-plan"})
            if (a.has(key)) sources[key] = fs::canonical(a.at(key));
        if (qual) sources["worker"] = fs::canonical(cube.worker);
        pins = hashes(sources);
        if (settings.contains(checkpoint_key)) require(settings.at(checkpoint_key) == pins.at("checkpoint"),"trusted checkpoint mismatch");
        auto doc = manifest(sources.at("dataset"));
        cube.side = doc.at("side");
        cube.volume();
        require(!qual || (cube.border >= 8 && cube.border%2 == 0 && cube.side%64 == 0),"invalid Qual border or side");
        require(rim >= 0 && rim < cube.side/2,"invalid reference border");
        std::set<std::string> allowed;
        for (auto& row : doc.at("windows")) {
            if (row.at("split") != "calibration") allowed.insert(row.at("sha256").get<std::string>());
            windows[row.at("split")].push_back(row);
        }
        if (a.has("reconstruction-plan")) {
            plans = read(sources.at("reconstruction-plan"));
            require(plans.is_object() && !plans.empty(),"invalid reconstruction plans");
            for (auto& [key,value] : plans.items()) require(allowed.contains(key),"reconstruction requires search or validation crops");
        }
        auto limits = defaults(cube.model);
        for (const auto& pair : a.limits) {
            auto eq = pair.find('=');
            auto key = pair.substr(0,eq);
            require(eq != pair.npos && limits.contains(key),"unknown limit "+key);
            double value = Args({"--value="+pair.substr(eq+1)},{"value"}).number("value",-1.);
            require(value >= 0 && (key != "min_dice" || value <= 1),"invalid limit");
            limits[key] = value;
        }
        info = {{"fp32_qdq",cube.device == "cpu" && !a.has("legacy-qdq")},{"distill",a.has("distill")},
                {"reference_border",rim},{"protect_phase",phase},{"overlap_power",power},
                {"coordinator_sha256",pins.value("coordinator",Json(nullptr))},{"plans_sha256",fingerprint(plans)},
                {"model",cube.model},{"side",cube.side},{"device",cube.device},{"border",cube.border},
                {"checkpoint_sha256",pins.at("checkpoint")},{"binary_sha256",pins.at("binary")},
                {"worker_sha256",pins.value("worker",Json(nullptr))},{"dataset_sha256",pins.at("dataset")},
                {"accelerate",packed},{"limits",limits},{"code",{{"quant-offline",pins.at("offline")}}},{"settings",settings}};
        info.update(surface);
        auto identity = root/"study.json";
        if (fs::exists(identity)) require(read(identity) == info,"study inputs changed, choose a fresh output directory");
        else {
            require(fs::is_empty(root),"unexpected files in output directory");
            save(identity,info);
        }
    }
    void check_scale(const Json& doc,const std::string& source) const {
        require(cube.model != "winding" || doc.value("surface_input","scaled") == scale,source+" surface input mismatch");
    }
    void verify() const {
        require(hashes(sources) == pins && read(root/"study.json") == info,"study inputs changed");
        for (auto& [split,rows] : windows) for (auto& row : rows)
            require(row.at("sha256") == hash_file(row.at("path").get<std::string>()),"CT changed");
    }
    Json forward(const std::string& split,const std::string& mode,const Path& output,const Path& extra = {}) {
        const auto& records = windows.at(split);
        const bool warm = packed && split != "calibration" && records.size() == 1;
        if (!inputs.contains(split)) {
            Temp dir(root);
            auto staged = dir.path/"staged";
            std::ofstream stream(staged,std::ios::binary);
            stream.exceptions(std::ios::badbit|std::ios::failbit);
            for (auto& row : records) {
                const auto data = read_cube(row.at("path").get<std::string>(),cube.volume());
                require(row.at("sha256") == digest(data),"CT changed during staging");
                stream << data;
                if (warm) stream << data;
            }
            stream.close();
            inputs[split] = root/(split+".raw");
            fs::rename(staged,inputs.at(split));
        }
        Names cmd{sources.at("binary").string(),cube.device,cube.model,sources.at("checkpoint").string(),std::to_string(cube.side),mode};
        if (!extra.empty()) cmd.push_back(extra.string());
        Temp temp(root);
        const auto start = std::chrono::steady_clock::now();
        auto path = temp.path/"maps", log = temp.path/"log";
        int rc = process(cmd,inputs.at(split),path,log,settings);
        require(!rc,tail(log,4000));
        std::string text(Mapping(log).view());
        if (cube.model == "winding") check_surface(text,scale);
        const size_t bytes = cube.elements()*sizeof(float);
        require(fs::file_size(path) == (records.size()+warm)*bytes,"invalid native map length");
        if (warm) write_bytes(output,Mapping(path).view().substr(bytes),true);
        else fs::rename(path,output);
        std::vector<double> times;
        std::vector<size_t> calls;
        std::istringstream in(text);
        for (std::string key; in >> key;) {
            if (key == "forward_ms") {
                double x;
                require(bool(in >> x) && positive(x),"invalid forward time");
                times.push_back(x);
            } else if (key == "accelerated_total") {
                int64_t x;
                require(bool(in >> x) && x >= 0 && (calls.empty() || size_t(x) >= calls.back()),"invalid dispatch counts");
                calls.push_back(x);
            }
        }
        require(times.size() == records.size()+warm && times.size() == calls.size(),"missing window timing or dispatch counters");
        if (warm) times.erase(times.begin());
        Json timing = surface;
        timing.update({{"accelerated_calls",calls.back()-(warm ? calls.front() : 0)},{"extra_warmup",warm},
                       {"process_s",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()},
                       {"forward_ms",times},{"log",tail(log,2048)}});
        return timing;
    }
    void calibrate() {
        auto path = root/"calibration.json", teacher = root/"calibration.bin";
        if (fs::exists(path)) cal = read(path);
        else {
            Temp tmp(root);
            auto observations = tmp.path/"observations.json";
            auto timing = forward("calibration","calibrate",teacher,observations);
            Mapping data(teacher);
            for (float x : data.maps()) if (!std::isfinite(x)) throw std::invalid_argument("nonfinite calibration maps");
            cal = read(observations);
            check_scale(cal,"calibration");
            cal.update(surface);
            cal["study_sha256"] = fingerprint(info);
            save(root/"calibration-timing.json",timing,true);
            if (a.has("distill")) cal["teacher_sha256"] = digest(data.view());
            else fs::remove(teacher);
        }
        check_scale(cal,"calibration");
        require(!cal.at("layers").empty() && cal.at("windows") == windows.at("calibration").size(),"calibration coverage mismatch");
        require(cal.at("study_sha256") == fingerprint(info),"unrelated calibration");
        for (auto key : {"model","side","device","checkpoint_sha256"})
            require(cal.at(key) == info.at(key),"calibration metadata mismatch");
        if (a.has("distill")) require(cal.at("teacher_sha256") == hash_file(teacher),"changed teacher");
        if (!fs::exists(path)) save(path,cal);
    }
    Json profile(const Json& layers) {
        auto base = info;
        base.update({{"schema",schema_for(scale)},{"status","candidate"},{"layers",layers},
                     {"backend",cal.at("backend")},{"calibration_sha256",fingerprint(cal)}});
        if (a.has("distill") && std::any_of(layers.begin(),layers.end(),[](const Json& v){
            return v.at("weights") != "bf16" || v.at("activations") != "bf16";
        })) {
            auto key = fingerprint(base);
            if (!adapters.contains(key)) {
                Temp tmp(root);
                auto path = tmp.path/"base.json", student = tmp.path/"student.bin";
                save(path,raw_profile(base));
                forward("calibration","profile",student,path);
                adapters[key] = distill(path,Mapping(root/"calibration.bin").maps(),Mapping(student).maps());
            }
            base["output_adapter"] = adapters.at(key);
        }
        return base;
    }
    const Mapping& reference(const std::string& split) {
        if (!refs.contains(split)) {
            auto path = root/(split+"-bf16.bin"), metadata = root/(split+"-baseline.json");
            if (fs::exists(path) && fs::exists(metadata)) {
                auto timing = read(metadata);
                check_scale(timing,"cached BF16 reference");
                require(timing.at("sha256") == hash_file(path),"changed BF16 reference");
            } else {
                auto scores = root/(split+"-scores");
                require(!fs::exists(scores) || fs::is_empty(scores),"missing BF16 reference for cached scores");
                auto timing = forward(split,"bf16",path);
                timing["sha256"] = hash_file(path);
                save(metadata,timing,true);
            }
            refs[split] = std::make_unique<Mapping>(path);
            require(refs.at(split)->maps().size() == windows.at(split).size()*cube.elements(),"invalid BF16 reference size");
        }
        return *refs.at(split);
    }
    double reference_ms(const std::string& split) {
        reference(split);
        return median(read(root/(split+"-baseline.json")),windows.at(split).size());
    }
    Json evaluate(const Json& layers,const std::string& split = "search") {
        auto candidate = profile(layers);
        auto key = fingerprint(candidate);
        auto dir = root/(split+"-scores"), dest = dir/(key+".json");
        fs::create_directories(dir);
        const auto& records = windows.at(split);
        auto ref = reference(split).maps();
        auto pin = hash_file(root/(split+"-baseline.json"));
        if (fs::exists(dest)) {
            auto score = read(dest);
            check_scale(score,"cached score");
            auto checksum = score.value("score_sha256","");
            score.erase("score_sha256");
            require(checksum == fingerprint(score),"corrupt score cache");
            auto& rows = score.at("windows");
            require(score.at("profile_sha256") == key && score.at("baseline_sha256") == pin &&
                    rows.size() == records.size(),"corrupt score cache");
            for (size_t i=0; i<rows.size(); ++i)
                require(rows.at(i).at("sha256") == records.at(i).at("sha256") &&
                        rows.at(i).at("passed") == rows.at(i).at("violations").empty(),"corrupt score cache");
            if (!score.value("unsupported",false)) aggregate(score);
            return score;
        }
        Temp tmp(root);
        auto path = tmp.path/"candidate.json", output = tmp.path/"maps.bin";
        save(path,raw_profile(candidate));
        auto timing = forward(split,"profile",output,path);
        timing["reference_pass_required"] = dual;
        Mapping pred(output);
        auto n = cube.elements(), volume = cube.volume(), side = size_t(cube.side);
        Json rows = Json::array();
        for (size_t i=0; i<records.size(); ++i) {
            const auto& record = records.at(i);
            auto x = ref.subspan(i*n,n), y = pred.maps().subspan(i*n,n);
            std::vector<float> corrected;
            if (dual) {
                corrected.assign(y.begin(),y.end());
                for (size_t j=0; j<volume; ++j) {
                    auto edge = [&](size_t k){return k < size_t(rim) || k >= side-rim;};
                    if (edge(j%side) || edge(j/side%side) || edge(j/side/side))
                        for (size_t k=j; k<n; k+=volume) corrected[k] = x[k];
                    else if (phase) corrected[volume+j] = x[volume+j];
                }
                y = corrected;
            }
            auto row = geometry(cube,x,y,info.at("limits"));
            auto hash = record.at("sha256").get<std::string>();
            if (plans.contains(hash)) {
                auto plan = plans.at(hash);
                plan["overlap_power"] = power;
                const auto ct = read_cube(record.at("path").get<std::string>(),volume);
                require(digest(ct) == hash,"reconstruction CT changed");
                auto result = score_maps(sources.at("coordinator"),plan,ct,x,y,tmp.path/std::to_string(i));
                row["passed"] = row.at("passed") && result.at("passed");
                row["penalty"] = std::max(row.at("penalty"),result.at("penalty"));
                for (auto& v : result.at("violations")) row["violations"].push_back("reconstruction: "+v.get<std::string>());
                row["reconstruction"] = std::move(result);
            }
            row["sha256"] = hash;
            rows.push_back(std::move(row));
        }
        auto score = surface;
        score.update({{"windows",rows},{"timing",timing},{"profile_sha256",key},{"baseline_sha256",pin}});
        aggregate(score);
        if (packed) {
            if (timing.at("accelerated_calls") != layers.size()*rows.size())
                score.update({{"passed",false},{"unsupported",true},{"penalty",std::max(2.,score.at("penalty").get<double>())}});
            score["latency_ms"] = median(timing,rows.size());
        }
        score["score_sha256"] = fingerprint(score);
        save(dest,score);
        score.erase("score_sha256");
        return score;
    }
    void optimize(bool sweep) {
        Json request{{"calibration",cal},{"objective",objective},{"native_only",packed},
                     {"formats",a.get("formats","fp8,nvfp4")},{"sensitivity",sweep}};
        auto history = root/"sensitivity.json";
        auto receipt = root/"sensitivity-digest.json";
        auto probe_digests = [&](const Json& probes) {
            return Json{{"history_sha256",fingerprint(probes)},{"calibration_sha256",fingerprint(cal)}};
        };
        if (sweep) {
            if (a.has("sensitivity-budget")) request["budget"] = a.number("sensitivity-budget",0);
            auto result = search(request,[&](const Json& layers){return evaluate(layers);});
            save(history,result.at("history"),true);
            save(receipt,probe_digests(result.at("history")),true);
            return;
        }
        request["budget"] = budget;
        if (fs::exists(history) || fs::exists(receipt)) {
            require(fs::is_regular_file(history) && fs::is_regular_file(receipt),"missing sensitivity digest or history");
            auto probes = read(history);
            for (const auto& probe : probes) check_scale(probe.at("result"),"sensitivity history");
            require(read(receipt) == probe_digests(probes),"sensitivity digest mismatch");
            request["sensitivity_history"] = std::move(probes);
        }
        if (packed || objective == "speed-quality") request["reference_ms"] = reference_ms("search");
        if (packed) request["baseline_ms"] = request.at("reference_ms");
        auto outcome = search(request,[&](const Json& layers) {
            auto score = evaluate(layers);
            double extra = dual ? 1 : 0;
            if (a.has("adaptive")) {
                auto policy = fit_policy(score.at("windows"));
                score["passed"] = acceptable(score,policy,max_retry);
                score["retry_fraction"] = policy.at("calibration").at("fallback_fraction");
                if (!dual) extra = score.at("retry_fraction");
            }
            if (packed) score["latency_ms"] = score.at("latency_ms").get<double>()+extra*request.at("baseline_ms").get<double>();
            return score;
        });
        save(root/"search.json",outcome.at("history"),true);
        if (objective == "speed-quality") {
            outcome["frontier"].update(surface);
            save(root/"frontier.json",outcome.at("frontier"),true);
        }
        bool feasible = !outcome.at("layers").empty();
        require(feasible || outcome.contains("rejected"),"no supported quantized candidate was evaluated");
        auto& layers = outcome.at(feasible ? "layers" : "rejected");
        auto& control = outcome.at("control");
        if (!control.empty() && cube.device == "cpu") {
            Temp tmp(root);
            auto path = tmp.path/"control.json", maps = tmp.path/"control.bin";
            save(path,raw_profile(profile(control)));
            forward("search","profile",maps,path);
            bool exact = Mapping(maps).view() == reference("search").view();
            Json record = surface;
            record["bitwise_equal"] = exact;
            for (auto& [key,value] : control.items()) record["layers"].push_back(key);
            save(root/"search-control.json",record,true);
            require(exact || a.has("legacy-qdq"),"SmoothQuant identity control failed");
        }
        auto score = evaluate(layers), chosen = profile(layers);
        auto policy = a.has("adaptive") ? fit_policy(score.at("windows")) : Json(nullptr);
        chosen.update({{"objective",objective},{"adaptive",policy},{"max_retry",max_retry},
                       {"search_passed",feasible && acceptable(score,policy,max_retry)},{"search_score",score.at("profile_sha256")}});
        auto holdout = root/"holdout.json";
        require(!fs::exists(holdout) || read(holdout) == fingerprint(chosen),"holdout locked to another candidate");
        save(root/"selection.json",{{"candidate_sha256",fingerprint(chosen)}},true);
        save(root/"candidate.json",chosen,true);
    }
    void validate() {
        auto chosen = read(root/"candidate.json");
        auto pin = fingerprint(chosen);
        require(read(root/"selection.json").at("candidate_sha256") == pin,"changed candidate since optimization");
        auto base = profile(chosen.at("layers"));
        for (auto key : {"objective","adaptive","max_retry","search_passed","search_score"}) base[key] = chosen.at(key);
        require(base == chosen,"changed candidate");
        auto score = evaluate(chosen.at("layers"));
        require(score.at("profile_sha256") == chosen.at("search_score"),"candidate changed since search");
        auto& policy = chosen.at("adaptive");
        if (!policy.is_null()) require(policy == fit_policy(score.at("windows")),"policy changed after search");
        auto holdout = root/"holdout.json";
        if (fs::exists(holdout)) require(read(holdout) == pin,"holdout already used by another candidate");
        else save(holdout,pin);
        auto report = evaluate(chosen.at("layers"),"validation");
        auto stats = policy.is_null() ? Json(nullptr) : audit(policy,report.at("windows"));
        double limit = chosen.at("max_retry");
        bool ok = chosen.at("search_passed") && acceptable(score,policy,limit) && acceptable(report,policy,limit);
        Json speed = Json::object();
        if (chosen.at("objective") == "speed-quality") {
            double baseline = reference_ms("validation"), retry = stats.is_null() ? 0. : stats.at("fallback_fraction").get<double>();
            speed = cost_model(cal.at("layers"),chosen.at("layers"),baseline,retry);
            if (packed && !report.value("unsupported",false)) {
                speed["estimated_retry_fraction"] = retry;
                speed["measured_speedup"] = baseline/(report.at("latency_ms").get<double>()+retry*baseline);
                ok &= speed.at("measured_speedup") > 1;
            } else ok &= speed.at("modeled_speedup") > 1;
        }
        auto status = ok ? "validated" : "rejected";
        report.update({{"raw_passed",report.at("passed")},{"speed",speed},{"accepted",ok},{"adaptive_audit",stats},
                       {"status",status},{"candidate_sha256",pin}});
        verify();
        const auto validation = root/"validation.json";
        if (fs::exists(validation)) require(read(validation) == report,"changed validation report");
        else save(validation,report);
        chosen.update({{"status",status},{"validation_sha256",fingerprint(report)}});
        require(pins.at("offline") == hash_file(sources.at("offline")),"offline comparator changed");
        save(root/"profile.json",chosen,true);
        std::cout << Json{{"status",status},{"report",(root/"validation.json").string()}} << '\n';
    }
};
} // namespace
void pipeline(const Names& args,const Path& executable) {
    Args a(args,{"binary","worker","model","surface-input","device","dataset","checkpoint","output","objective","budget",
                 "sensitivity-budget","formats","border","limit","reference-border","overlap-power","coordinator",
                 "reconstruction-plan","max-retry"},{"accelerate","adaptive","legacy-qdq","protect-phase","distill"});
    require(a.positional.size() == 1,"pipeline requires a stage");
    auto stage = a.positional.front();
    require(std::set<std::string>{"run","calibrate","sensitivity","optimize","validate"}.contains(stage),"unknown stage");
    Study study(a,executable);
    study.calibrate();
    if (stage == "run" || stage == "sensitivity") study.optimize(true);
    if (stage == "run" || stage == "optimize") study.optimize(false);
    if (stage == "run" || stage == "validate") study.validate();
    else {
        study.verify();
        std::cout << study.root.string() << '\n';
    }
}
} // namespace quant
