#include "wf/json.hpp"

#include <atomic>
#include <stdexcept>

#if WF_ONLINE_FETCH
#include <curl/curl.h>

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <memory>
#endif

namespace wf::flow {
#if WF_ONLINE_FETCH
namespace {
std::string environment(const char* key) {
    const auto* value = std::getenv(key);
    return value ? value : "";
}

void check_header(const std::string& value) {
    if (value.size() > 16384 || std::any_of(value.begin(), value.end(), [](char c) {
            return c < '!' || c > '~';
        }))
        throw std::invalid_argument("invalid Studio header value");
}

std::size_t receive(char* data, std::size_t size, std::size_t count, void* context) noexcept {
    auto& output = *static_cast<std::string*>(context);
    // Studio includes both a text copy and a structured copy of each download.
    if (size != 1 || count > (16U << 20) - output.size()) return 0;
    try {
        output.append(data, count);
        return count;
    } catch (...) {
        return 0;
    }
}

bool canonical_base64(std::string_view text) {
    constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (text.size() % 4 != 0) return false;
    const unsigned padding = text.ends_with("==") ? 2U : text.ends_with('=') ? 1U : 0U;
    text.remove_suffix(padding);
    if (text.find_first_not_of(alphabet) != std::string_view::npos) return false;
    // Unused bits of the last sextet must be zero.
    return !padding || (alphabet.find(text.back()) & (padding == 2 ? 15U : 3U)) == 0;
}

bool matches_range(const Json& metadata, std::string_view encoded) {
    const auto size = encoded.size()/4*3 - encoded.ends_with('=') - encoded.ends_with("==");
    if (!size) return false;
    if (!metadata.has("content-range")) {
        constexpr std::string_view prefix = "multipart/byteranges; boundary=";
        if (!metadata.has("content-type") || !metadata.has("content-length")) return false;
        const auto& type = metadata.at("content-type").str();
        return type.starts_with(prefix) && type.size() > prefix.size() &&
               metadata.at("content-length").str() == std::to_string(size);
    }
    std::string_view range = metadata.at("content-range").str();
    if (!range.starts_with("bytes ")) return false;
    range.remove_prefix(6);
    auto number = [&](std::size_t& value) {
        const auto parsed = std::from_chars(range.data(), range.data()+range.size(), value);
        if (parsed.ec != std::errc{}) return false;
        range.remove_prefix(static_cast<std::size_t>(parsed.ptr-range.data()));
        return true;
    };
    std::size_t first, last, total;
    if (!number(first) || !range.starts_with('-')) return false;
    range.remove_prefix(1);
    if (!number(last) || !range.starts_with('/')) return false;
    range.remove_prefix(1);
    return number(total) && range.empty() && first <= last && last < total && size == last-first+1;
}

int progress(void* context, curl_off_t, curl_off_t, curl_off_t, curl_off_t) noexcept {
    return static_cast<const std::atomic<int>*>(context)->load() != 0;
}

Json post(const std::string& body, const std::string& correlation, bool listing, std::atomic<int>& stopped) {
    if (body.size() > (4U << 20)) throw std::invalid_argument("Studio MCP request exceeds 4 MiB");
    auto url = environment("SPREZZATURA_STUDIO_URL");
    if (url.ends_with('/')) url.pop_back();
    if (url.ends_with("/mcp")) url.resize(url.size() - 4);
    const bool tls = url.starts_with("https://");
    const bool local = url.starts_with("http://127.0.0.1") || url.starts_with("http://[::1]");
    if (!tls && !local) throw std::invalid_argument("Studio requires HTTPS or literal HTTP loopback");
    const auto authority = url.substr(tls ? 8U : 7U);
    if (authority.empty() ||
        authority.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.:-[]")
            != std::string::npos)
        throw std::invalid_argument("SPREZZATURA_STUDIO_URL requires HTTPS or literal HTTP loopback");
    if (local) {
        const auto host = authority.starts_with('[') ? std::string_view("[::1]") : std::string_view("127.0.0.1");
        const auto suffix = authority.substr(host.size());
        if (!suffix.empty() && (suffix.front() != ':' || suffix.size() == 1 ||
                               suffix.find_first_not_of("0123456789", 1) != std::string::npos))
            throw std::invalid_argument("invalid Studio loopback port");
    }
    url += "/mcp";
    const auto token = environment("SPREZZATURA_STUDIO_TOKEN");
    const auto user = environment("SPREZZATURA_STUDIO_USER");
    if (tls ? token.empty() || !user.empty() : user.empty() || !token.empty())
        throw std::invalid_argument("Studio requires a bearer token over HTTPS or a development user over HTTP loopback");
    check_header(token);
    check_header(user);
    check_header(correlation);

    static const auto initialized = curl_global_init(CURL_GLOBAL_DEFAULT);
    if (initialized != CURLE_OK) throw std::runtime_error("cannot initialize libcurl");
    std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers(nullptr, curl_slist_free_all);
    auto append = [&](const std::string& line) {
        auto* head = curl_slist_append(headers.get(), line.c_str());
        if (!head) throw std::bad_alloc();
        (void)headers.release();
        headers.reset(head);
    };
    append("Content-Type: application/json");
    append("Accept: application/json, text/event-stream");
    append("MCP-Protocol-Version: 2025-11-25");
    append(token.empty() ? "X-Studio-User: " + user : "Authorization: Bearer " + token);
    if (!correlation.empty()) append("X-Correlation-ID: " + correlation);
    std::string response;
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> handle(curl_easy_init(), curl_easy_cleanup);
    if (!handle) throw std::runtime_error("cannot create Studio connection");
    auto set = [&](CURLoption option, auto value) {
        if (curl_easy_setopt(handle.get(), option, value) != CURLE_OK)
            throw std::runtime_error("cannot configure Studio connection");
    };
    set(CURLOPT_URL, url.c_str());
    set(CURLOPT_PROXY, "");
    set(CURLOPT_FOLLOWLOCATION, 0L);
    set(CURLOPT_SSL_VERIFYPEER, 1L);
    set(CURLOPT_SSL_VERIFYHOST, 2L);
    const auto ca = environment("SPREZZATURA_STUDIO_CA_BUNDLE");
    if (tls && !ca.empty()) set(CURLOPT_CAINFO, ca.c_str());
    set(CURLOPT_NOSIGNAL, 1L);
    set(CURLOPT_CONNECTTIMEOUT, 15L);
    set(CURLOPT_TIMEOUT, 120L);
    set(CURLOPT_HTTPHEADER, headers.get());
    set(CURLOPT_POSTFIELDS, body.c_str());
    set(CURLOPT_WRITEFUNCTION, receive);
    set(CURLOPT_WRITEDATA, &response);
    set(CURLOPT_XFERINFOFUNCTION, progress);
    set(CURLOPT_XFERINFODATA, &stopped);
    set(CURLOPT_NOPROGRESS, 0L);
    if (stopped.load()) return {};
    const auto status = curl_easy_perform(handle.get());
    if (stopped.load()) return {};
    if (status != CURLE_OK)
        throw std::runtime_error(std::string("Studio request failed: ") + curl_easy_strerror(status));
    long code = 0;
    if (curl_easy_getinfo(handle.get(), CURLINFO_RESPONSE_CODE, &code) != CURLE_OK)
        throw std::runtime_error("missing Studio HTTP status");
    if (code != 200) {
        auto error = Json();
        try {
            error = parse_json(response);
        } catch (const std::invalid_argument&) {
            // A reverse proxy can return an HTML error or an empty redirect.
        }
        return Json(Json::Object{{"status", Json(Json::Number{std::to_string(code)})},
                                 {"body", std::move(error)}});
    }
    const auto rpc = parse_json(response);
    if (rpc.at("jsonrpc").str() != "2.0" || rpc.at("id").integer() != 1 || rpc.has("error") == rpc.has("result"))
        throw std::runtime_error("invalid Studio RPC response");
    if (rpc.has("error")) return rpc;
    const auto& result = rpc.at("result");
    if (listing) {
        (void)result.at("tools").array();
        return result;
    }
    if (result.has("structuredContent")) {
        const auto& content = result.at("structuredContent");
        const auto http = content.at("status").integer();
        if (http < 100 || http > 599 || !content.at("headers").is_object() ||
            content.has("body") == content.has("body_base64") ||
            (http >= 400) != result.at("isError").boolean())
            throw std::runtime_error("inconsistent Studio tool status");
        if (http == 206 && !content.has("body_base64"))
            throw std::runtime_error("missing Studio body_base64 for partial response");
        if (content.has("body_base64")) {
            const auto& bytes = content.at("body_base64");
            if (!bytes.is_string() || !canonical_base64(bytes.str()))
                throw std::runtime_error("invalid Studio body_base64");
            if (http == 206 && !matches_range(content.at("headers"), bytes.str()))
                throw std::runtime_error("invalid Studio content-range");
        }
        return content;
    }
    if (result.at("isError").boolean()) return result;
    throw std::runtime_error("missing Studio tool result");
}
}  // namespace

Json studio_request(const std::string& tool, const Json& arguments, const std::string& correlation,
                    std::atomic<int>& stopped) {
    const std::string prefix = R"({"jsonrpc":"2.0","id":1,"method":)";
    if (tool.empty()) return post(prefix + R"("tools/list","params":{}})", correlation, true, stopped);
    if (tool.size() > 64 || tool.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
            != std::string::npos)
        throw std::invalid_argument("invalid Studio tool name");
    if (arguments.has("headers")) {
        for (const auto& [name, value] : arguments.at("headers").object()) {
            std::string lower = name;
            for (auto& c : lower)
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
            if (lower == "authorization" || lower == "x-studio-user" || lower == "x-correlation-id")
                throw std::invalid_argument("Studio identity and correlation overrides are forbidden");
            if (value.is_string() && value.str().find_first_of("\r\n\0", 0, 3) != std::string::npos)
                throw std::invalid_argument("invalid Studio tool header");
        }
    }
    return post(prefix + R"("tools/call","params":{"name":)" + quote_json(tool) +
                R"(,"arguments":)" + arguments.dump() + "}}", correlation, false, stopped);
}
#else
Json studio_request(const std::string&, const Json&, const std::string&, std::atomic<int>&) {
    throw std::invalid_argument("Studio client requires WF_CURL=ON");
}
#endif
}  // namespace wf::flow
