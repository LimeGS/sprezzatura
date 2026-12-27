#include "wf/volume_source.hpp"
#include "wf/pipeline.hpp"

#include <filesystem>
#include <set>
#include <stdexcept>

namespace wf::flow {
namespace {
namespace fs = std::filesystem;

void require_arg(bool ok, const std::string& msg) {
    if (!ok) throw std::invalid_argument(msg);
}

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

void check_keys(const Json& obj, const std::set<std::string>& allowed, const char* label) {
    for (const auto& [k, v] : obj.object()) {
        (void)v;
        require_arg(allowed.contains(k), std::string("unexpected key '") + k + "' in " + label);
    }
}

bool read_bool(const Json& obj, const char* key, bool fallback) {
    return obj.has(key) ? obj.at(key).boolean() : fallback;
}

std::size_t read_size(const Json& obj, const char* key, std::size_t fallback) {
    return obj.has(key) ? obj.at(key).size_value() : fallback;
}

std::string read_str(const Json& obj, const char* key, const std::string& fallback) {
    return obj.has(key) ? obj.at(key).str() : fallback;
}

Json json_size(std::size_t v) {
    return Json(Json::Number{std::to_string(v)});
}

bool paths_overlap(const Path& a_raw, const Path& b_raw) {
    const Path a = fs::weakly_canonical(fs::absolute(a_raw));
    const Path b = fs::weakly_canonical(fs::absolute(b_raw));
    if (a == b) return true;
    const Path rel_ab = a.lexically_relative(b);
    if (!rel_ab.empty() && *rel_ab.begin() != "..") return true;
    const Path rel_ba = b.lexically_relative(a);
    if (!rel_ba.empty() && *rel_ba.begin() != "..") return true;
    return false;
}

} // namespace

VolumeDefaults parse_volume_defaults(const Json& cfg, const Path& base_dir) {
    VolumeDefaults out;
    if (cfg.has("cache_dir")) {
        const std::string& cd = cfg.at("cache_dir").str();
        require_arg(!cd.empty() && cd.find('\0') == std::string::npos, "cache_dir must not be empty");
        out.cache_dir = Path(cd).is_relative() ? (base_dir / cd) : Path(cd);
    }
    out.online = read_bool(cfg, "online", false);
    out.max_cache_bytes = read_size(cfg, "max_cache_bytes", 0);
    return out;
}

struct VolumeSource::Impl {
    Path path;
    std::string local_sha;
    bool pinned_local = false;
    std::unique_ptr<ZarrCache> remote;
    std::unique_ptr<ArrayReader> local_reader;
    std::vector<std::size_t> cached_shape;
    std::vector<std::size_t> cached_chunks;
};

VolumeSource::VolumeSource() = default;
VolumeSource::~VolumeSource() = default;
VolumeSource::VolumeSource(VolumeSource&&) noexcept = default;
VolumeSource& VolumeSource::operator=(VolumeSource&&) noexcept = default;

VolumeSource VolumeSource::open_local(const Path& local_path, bool pin_local) {
    require_arg(!local_path.empty() && local_path.native().find('\0') == std::string::npos,
                "invalid local volume path");
    VolumeSource vs;
    vs.impl_ = std::make_unique<Impl>();
    vs.impl_->path = fs::canonical(local_path);
    if (pin_local) {
        vs.impl_->local_sha = artifact_hash(vs.impl_->path);
        vs.impl_->pinned_local = true;
    }
    vs.impl_->local_reader = std::make_unique<ArrayReader>(vs.impl_->path);
    vs.impl_->cached_shape = vs.impl_->local_reader->shape();
    vs.impl_->cached_chunks = vs.impl_->local_reader->chunks();
    return vs;
}

VolumeSource VolumeSource::open_spec(const Json& spec, const char* label, const Path& base_dir,
                                     const VolumeDefaults& defaults,
                                     const VolumeOpenOptions& open_opt,
                                     const detail::StatusBatchTransport* test_transport) {
    if (spec.is_string()) {
        const std::string& raw = spec.str();
        require_arg(!raw.empty() && raw.find('\0') == std::string::npos,
                    std::string("invalid source path for ") + label);
        const Path resolved = Path(raw).is_relative() ? (base_dir / raw) : Path(raw);
        if (!open_opt.forbidden_output.empty()) {
            require(!paths_overlap(open_opt.forbidden_output, resolved), "output overlaps source");
        }
        return open_local(resolved, open_opt.pin_local);
    }
    require_arg(spec.is_object(), std::string("expected path string or object spec for ") + label);
    if (!spec.has("url")) {
        std::set<std::string> allowed{"path", "sha256"};
        if (open_opt.allow_crop_keys) {
            allowed.insert("lo");
            allowed.insert("hi");
        }
        check_keys(spec, allowed, label);
        if (open_opt.require_sha256_on_object) {
            require_arg(spec.has("sha256"), std::string("expected sha256 digest for ") + label);
        }
        const std::string& raw = spec.at("path").str();
        require_arg(!raw.empty() && raw.find('\0') == std::string::npos,
                    std::string("invalid source path for ") + label);
        const Path resolved = Path(raw).is_relative() ? (base_dir / raw) : Path(raw);
        if (!open_opt.forbidden_output.empty()) {
            require(!paths_overlap(open_opt.forbidden_output, resolved), "output overlaps source");
        }
        const bool need_hash = open_opt.pin_local || spec.has("sha256");
        VolumeSource vs = open_local(resolved, need_hash);
        if (spec.has("sha256")) {
            require(vs.impl_->local_sha == spec.at("sha256").str(),
                    std::string("source SHA-256 digest mismatch for ") + label);
        }
        return vs;
    }

    std::set<std::string> allowed{
        "url", "cache_dir", "zarr_json_sha256", "zarray_sha256", "metadata_sha256",
        "format", "online", "max_cache_bytes", "allow_sparse_404"};
    if (open_opt.allow_crop_keys) {
        allowed.insert("lo");
        allowed.insert("hi");
    }
    check_keys(spec, allowed, label);

    RemoteZarrOptions ropt;
    ropt.url = spec.at("url").str();
    if (spec.has("cache_dir")) {
        const std::string& cd = spec.at("cache_dir").str();
        require_arg(!cd.empty() && cd.find('\0') == std::string::npos,
                    std::string("cache_dir must not be empty for remote input '") + label + "'");
        ropt.cache_dir = Path(cd).is_relative() ? (base_dir / cd) : Path(cd);
    } else {
        ropt.cache_dir = defaults.cache_dir;
    }
    require_arg(!ropt.cache_dir.empty(),
                std::string("remote Zarr input '") + label + "' requires cache_dir (inline or top-level)");
    if (!open_opt.forbidden_output.empty()) {
        require(!paths_overlap(open_opt.forbidden_output, ropt.cache_dir),
                "output overlaps remote cache_dir");
    }
    ropt.format = read_str(spec, "format", "auto");
    ropt.online = read_bool(spec, "online", defaults.online);
    ropt.max_cache_bytes = read_size(spec, "max_cache_bytes", defaults.max_cache_bytes);
    ropt.allow_sparse_404 = read_bool(spec, "allow_sparse_404", true);

    int pin_count = 0;
    if (spec.has("zarr_json_sha256")) {
        ropt.metadata_sha256 = spec.at("zarr_json_sha256").str();
        if (ropt.format == "auto") ropt.format = "v3";
        ++pin_count;
    }
    if (spec.has("zarray_sha256")) {
        ropt.metadata_sha256 = spec.at("zarray_sha256").str();
        if (ropt.format == "auto") ropt.format = "v2";
        ++pin_count;
    }
    if (spec.has("metadata_sha256")) {
        ropt.metadata_sha256 = spec.at("metadata_sha256").str();
        ++pin_count;
    }
    require_arg(pin_count <= 1,
                std::string("specify at most one metadata SHA-256 key for remote input '") + label + "'");
    require_arg(pin_count == 0 || !ropt.metadata_sha256.empty(),
                std::string("metadata SHA-256 must not be empty for remote input '") + label + "'");

    VolumeSource vs;
    vs.impl_ = std::make_unique<Impl>();
    vs.impl_->remote = test_transport ? std::make_unique<ZarrCache>(ropt, *test_transport)
                                      : std::make_unique<ZarrCache>(ropt);
    vs.impl_->path = vs.impl_->remote->local_root();
    vs.impl_->cached_shape = vs.impl_->remote->shape();
    vs.impl_->cached_chunks = vs.impl_->remote->chunks();
    return vs;
}

VolumeSource VolumeSource::open_optional(const Json& cfg, const char* key, const Path& base_dir,
                                         const VolumeDefaults& defaults,
                                         const VolumeOpenOptions& open_opt,
                                         const detail::StatusBatchTransport* test_transport) {
    if (!cfg.has(key)) return {};
    return open_spec(cfg.at(key), key, base_dir, defaults, open_opt, test_transport);
}

VolumeSource VolumeSource::open_required(const Json& cfg, const char* key, const Path& base_dir,
                                         const VolumeDefaults& defaults,
                                         const VolumeOpenOptions& open_opt,
                                         const detail::StatusBatchTransport* test_transport) {
    return open_spec(cfg.at(key), key, base_dir, defaults, open_opt, test_transport);
}

bool VolumeSource::empty() const noexcept { return !impl_; }
bool VolumeSource::is_remote() const noexcept { return impl_ && impl_->remote != nullptr; }

const Path& VolumeSource::path() const noexcept {
    static const Path kEmpty;
    return impl_ ? impl_->path : kEmpty;
}

const std::string& VolumeSource::local_sha256() const noexcept {
    static const std::string kEmpty;
    return impl_ ? impl_->local_sha : kEmpty;
}

std::string VolumeSource::digest() const {
    if (!impl_) return {};
    if (impl_->remote) return impl_->remote->stats().metadata_sha256;
    return impl_->local_sha;
}

std::string VolumeSource::source_id() const {
    if (!impl_) return {};
    if (impl_->remote) {
        const auto st = impl_->remote->stats();
        return st.canonical_url + "@" + st.metadata_sha256;
    }
    return impl_->path.string();
}

std::size_t VolumeSource::absent_chunk_reads() const {
    if (!impl_) return 0;
    if (impl_->remote) return impl_->remote->absent_chunk_reads();
    return impl_->local_reader ? impl_->local_reader->absent_chunk_reads() : 0;
}

ZarrCache* VolumeSource::cache() const noexcept {
    return impl_ ? impl_->remote.get() : nullptr;
}

const std::vector<std::size_t>& VolumeSource::shape() const {
    require(impl_ != nullptr, "shape() on empty VolumeSource");
    return impl_->cached_shape;
}

const std::vector<std::size_t>& VolumeSource::chunks() const {
    require(impl_ != nullptr, "chunks() on empty VolumeSource");
    return impl_->cached_chunks;
}

void VolumeSource::check_no_output_overlap(const Path& output) const {
    if (!impl_) return;
    require(!paths_overlap(output, impl_->path), "output overlaps source");
}

void VolumeSource::ensure_crop(Shape lo, Shape hi) const {
    if (impl_ && impl_->remote) impl_->remote->ensure_crop(lo, hi);
}

void VolumeSource::prefetch_crop(Shape lo, Shape hi) const {
    if (impl_ && impl_->remote) impl_->remote->prefetch_crop(lo, hi);
}

void VolumeSource::wait_prefetch() const {
    if (impl_ && impl_->remote) impl_->remote->wait_prefetch();
}

Array VolumeSource::crop(Shape lo, Shape hi) const {
    require(impl_ != nullptr, "crop() on empty VolumeSource");
    if (impl_->remote) return impl_->remote->crop(lo, hi);
    return impl_->local_reader->crop(lo, hi);
}

void VolumeSource::bytes(Shape lo, Shape hi, unsigned char* output) const {
    require(impl_ != nullptr, "bytes() on empty VolumeSource");
    if (impl_->remote) {
        impl_->remote->bytes(lo, hi, output);
    } else {
        impl_->local_reader->bytes(lo, hi, output);
    }
}

Array VolumeSource::load_all() const {
    require(impl_ != nullptr, "load_all() on empty VolumeSource");
    require(impl_->cached_shape.size() == 3, "load_all() expects rank-3 ZYX volume");
    const Shape hi{impl_->cached_shape[0], impl_->cached_shape[1], impl_->cached_shape[2]};
    if (impl_->remote) return impl_->remote->crop(Shape{0, 0, 0}, hi);
    return load_array(impl_->path);
}

void VolumeSource::verify_pin() const {
    if (!impl_) return;
    if (impl_->remote) {
        impl_->remote->verify_metadata_pin();
    } else if (impl_->pinned_local) {
        require(artifact_hash(impl_->path) == impl_->local_sha,
                "source changed during execution: " + impl_->path.string());
    }
}

Json VolumeSource::remote_receipt_json() const {
    if (!impl_ || !impl_->remote) return Json{};
    const ZarrCacheStats st = impl_->remote->stats();
    return Json(Json::Object{
        {"url", Json(st.canonical_url)},
        {"format", Json(st.format)},
        {"metadata_sha256", Json(st.metadata_sha256)},
        {"local_cache_root", Json(st.local_root.string())},
        {"chunks_hit", json_size(st.chunks_hit)},
        {"chunks_downloaded", json_size(st.chunks_downloaded)},
        {"chunks_absent", json_size(st.chunks_absent)},
        {"bytes_downloaded", json_size(st.bytes_downloaded)},
    });
}

} // namespace wf::flow
