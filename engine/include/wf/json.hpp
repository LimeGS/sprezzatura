#pragma once

#include "wf/workflow.hpp"

#include <cstdint>
#include <map>
#include <string_view>
#include <utility>
#include <variant>

namespace wf::flow {

// Strict RFC 8259 input. Preserve number text so dimensions and counters never
// pass through a rounded double when validating an integer contract.
class Json {
public:
    struct Number { std::string text; };
    using List = std::vector<Json>;
    using Object = std::map<std::string, Json>;

    Json() = default;
    explicit Json(bool v) : value_(v) {}
    explicit Json(Number v) : value_(std::move(v)) {}
    explicit Json(std::string v) : value_(std::move(v)) {}
    explicit Json(List v) : value_(std::move(v)) {}
    explicit Json(Object v) : value_(std::move(v)) {}
    bool is_null() const { return std::holds_alternative<std::monostate>(value_); }
    bool is_bool() const { return std::holds_alternative<bool>(value_); }
    bool is_number() const { return std::holds_alternative<Number>(value_); }
    bool is_string() const { return std::holds_alternative<std::string>(value_); }
    bool is_array() const { return std::holds_alternative<List>(value_); }
    bool is_object() const { return std::holds_alternative<Object>(value_); }
    double number() const;
    std::int64_t integer() const;
    std::size_t size_value() const;
    bool boolean() const;
    const std::string& str() const;
    const List& array() const;
    const Object& object() const;
    bool has(const std::string& key) const;
    const Json& at(const std::string& key) const;
    std::string dump() const;

private:
    std::variant<std::monostate, bool, Number, std::string, List, Object> value_;
};

Json parse_json(std::string_view text);
Json read_json(const Path& filename);
std::string quote_json(std::string_view text);
}  // namespace wf::flow
