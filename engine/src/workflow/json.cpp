#include "wf/json.hpp"

#include <charconv>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace wf::flow {
namespace {
using Error = std::invalid_argument;
constexpr std::size_t max_bytes = 16U << 20;
constexpr std::size_t max_objects = 500000;

template <typename T>
T numeric(const std::string& text) {
    T value{};
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(value))
        throw Error("not a representable JSON number of the requested type");
    return value;
}

// Reject non-scalar values and overlong sequences before using input as a path.
void validate_utf8(std::string_view s) {
    for (std::size_t i = 0; i < s.size();) {
        const auto c = static_cast<unsigned char>(s[i++]);
        if (c < 0x80) continue;
        if (c < 0xc2 || c > 0xf4) throw Error("invalid UTF-8");
        unsigned n = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
        unsigned value = c & (0x3fU >> n);
        for (unsigned j = 0; j < n; ++j) {
            if (i == s.size() || (s[i] & 0xc0) != 0x80) throw Error("truncated UTF-8");
            value = (value << 6) | (s[i++] & 63);
        }
        if ((n == 2 && value < 0x800) || (n == 3 && value < 0x10000)
            || (value >= 0xd800 && value <= 0xdfff) || value > 0x10ffff)
            throw Error("invalid UTF-8 code point");
    }
}

void append_utf8(std::string& out, unsigned code) {
    if (code < 128) {
        out += static_cast<char>(code);
        return;
    }
    const unsigned n = code < 2048 ? 1 : code < 65536 ? 2 : 3;
    out += static_cast<char>((n == 1 ? 0xc0 : n == 2 ? 0xe0 : 0xf0) | (code >> (6*n)));
    for (unsigned i = n; i; --i)
        out += static_cast<char>(0x80 | ((code >> (6*(i-1))) & 63));
}

class Parser {
    std::string_view text_;
    std::size_t cursor_ = 0, remaining_ = max_objects;

    [[noreturn]] void fail() const {
        throw Error("invalid or oversized JSON at byte " + std::to_string(cursor_));
    }
    char peek() const { return cursor_ == text_.size() ? '\0' : text_[cursor_]; }
    char next() {
        if (cursor_ == text_.size()) fail();
        return text_[cursor_++];
    }
    void space() {
        while (peek() == ' ' || peek() == '\t' || peek() == '\n' || peek() == '\r') ++cursor_;
    }
    bool take(char c) {
        if (peek() != c) return false;
        ++cursor_;
        return true;
    }
    void need(char c) { if (!take(c)) fail(); }
    unsigned hex() {
        unsigned val = 0;
        for (int i = 0; i < 4; ++i) {
            char c = next();
            val *= 16;
            if (c >= '0' && c <= '9') val += static_cast<unsigned int>(c - '0');
            else if (c >= 'a' && c <= 'f') val += static_cast<unsigned int>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') val += static_cast<unsigned int>(c - 'A' + 10);
            else fail();
        }
        return val;
    }
    std::string string() {
        need('"');
        std::string s;
        while (!take('"')) {
            char c = next();
            if (static_cast<unsigned char>(c) < 32) fail();
            if (c != '\\') {
                s += c;
                continue;
            }
            switch (c = next()) {
                case '"': case '\\': case '/': s += c; break;
                case 'n': s += '\n'; break;
                case 'r': s += '\r'; break;
                case 't': s += '\t'; break;
                case 'b': s += '\b'; break;
                case 'f': s += '\f'; break;
                case 'u': {
                    auto code = hex();
                    if (code >= 0xd800 && code <= 0xdbff) {
                        need('\\');
                        need('u');
                        const auto low = hex();
                        if (low < 0xdc00 || low > 0xdfff) fail();
                        code = 0x10000 + (code - 0xd800) * 0x400 + low - 0xdc00;
                    } else if (code >= 0xdc00 && code <= 0xdfff) fail();
                    append_utf8(s, code);
                    break;
                }
                default: fail();
            }
        }
        return s;
    }
    void digits() {
        const auto start = cursor_;
        while (peek() >= '0' && peek() <= '9') ++cursor_;
        if (start == cursor_) fail();
    }
    Json value(unsigned depth) {
        if (depth > 64 || !remaining_) fail();
        --remaining_;
        space();
        if (take('{')) {
            Json::Object result;
            space();
            if (take('}')) return Json(std::move(result));
            do {
                space();
                auto key = string();
                space();
                need(':');
                if (!result.emplace(std::move(key), value(depth+1)).second)
                    throw Error("duplicate JSON key");
                space();
            } while (take(','));
            need('}');
            return Json(std::move(result));
        }
        if (take('[')) {
            Json::List result;
            space();
            if (take(']')) return Json(std::move(result));
            do {
                result.emplace_back(value(depth+1));
                space();
            } while (take(','));
            need(']');
            return Json(std::move(result));
        }
        if (peek() == '"') return Json(string());
        if (text_.substr(cursor_,4) == "true") { cursor_ += 4; return Json(true); }
        if (text_.substr(cursor_,5) == "false") { cursor_ += 5; return Json(false); }
        if (text_.substr(cursor_,4) == "null") { cursor_ += 4; return Json(); }
        const auto start = cursor_;
        take('-');
        if (!take('0')) digits();
        if (take('.')) digits();
        if (take('E') || take('e')) {
            if (!take('+')) take('-');
            digits();
        }
        if (cursor_ - start > 256) fail();
        Json result(Json::Number{std::string(text_.substr(start, cursor_-start))});
        (void)result.number();
        return result;
    }
public:
    explicit Parser(std::string_view text) : text_(text) {}
    Json parse() {
        if (text_.size() > max_bytes) fail();
        validate_utf8(text_);
        Json result = value(0);
        space();
        if (cursor_ != text_.size()) fail();
        return result;
    }
};
} // namespace

Json parse_json(std::string_view text) { return Parser(text).parse(); }

Json read_json(const Path& path) {
    if (!std::filesystem::is_regular_file(path)) throw Error("expected regular JSON file");
    const auto n = std::filesystem::file_size(path);
    if (n > max_bytes) throw Error("JSON file exceeds 16 MiB");
    std::ifstream input(path, std::ios::binary);
    std::string text(static_cast<std::size_t>(n), '\0');
    if (!input.read(text.data(), static_cast<std::streamsize>(n)) || input.peek() != EOF)
        throw Error("cannot read JSON file or file changed");
    return parse_json(text);
}

std::string quote_json(std::string_view text) {
    validate_utf8(text);
    constexpr char hex[] = "0123456789abcdef";
    std::string result = "\"";
    for (const char ch : text) {
        const auto c = static_cast<unsigned char>(ch);
        if (c == '"' || c == '\\') result += '\\';
        if (c < 32) {
            result += "\\u00";
            result += hex[static_cast<std::size_t>(c >> 4)];
            result += hex[static_cast<std::size_t>(c & 15)];
        } else result += static_cast<char>(c);
    }
    return result + '"';
}

double Json::number() const {
    if (!is_number()) throw Error("expected JSON number");
    return numeric<double>(std::get<Number>(value_).text);
}
std::int64_t Json::integer() const {
    if (!is_number()) throw Error("expected JSON integer");
    return numeric<std::int64_t>(std::get<Number>(value_).text);
}
std::size_t Json::size_value() const {
    if (!is_number()) throw Error("expected nonnegative integer");
    return numeric<std::size_t>(std::get<Number>(value_).text);
}
bool Json::boolean() const {
    if (!is_bool()) throw Error("expected JSON boolean");
    return std::get<bool>(value_);
}
const std::string& Json::str() const {
    if (!is_string()) throw Error("expected JSON string");
    return std::get<std::string>(value_);
}
const Json::List& Json::array() const {
    if (!is_array()) throw Error("expected JSON array");
    return std::get<List>(value_);
}
const Json::Object& Json::object() const {
    if (!is_object()) throw Error("expected JSON object");
    return std::get<Object>(value_);
}
bool Json::has(const std::string& key) const { return object().contains(key); }
const Json& Json::at(const std::string& key) const {
    const auto& fields = object();
    auto it = fields.find(key);
    if (it == fields.end()) throw Error("missing JSON member " + key);
    return it->second;
}
std::string Json::dump() const {
    if (is_string()) return quote_json(str());
    if (is_number()) return std::get<Number>(value_).text;
    if (is_bool()) return boolean() ? "true" : "false";
    if (is_null()) return "null";
    auto list = is_array();
    std::string out(1, list ? '[' : '{');
    if (list) {
        for (const auto& val : array()) {
            if (out.size() > 1) out += ',';
            out += val.dump();
        }
    } else {
        for (const auto& [key,val] : object()) {
            if (out.size() > 1) out += ',';
            out += quote_json(key) + ':' + val.dump();
        }
    }
    return out + (list ? ']' : '}');
}
} // namespace wf::flow
