#pragma once
/// @file
/// @brief Bounded JSON parser and value type.

#include "wf/workflow.hpp"

#include <cstdint>
#include <map>
#include <string_view>
#include <utility>
#include <variant>

namespace wf::flow {

/// The parser accepts a bounded subset of RFC 8259. Each Json owns its data.
/// Integer accessors read the original number text to avoid FP64 rounding.
/// References from accessors borrow storage from the unmodified owner.
class Json {
public:
    /// A number kept as its original text.
    struct Number { std::string text; /**< Original number text. */ };
    /// JSON array.
    using List = std::vector<Json>;
    /// JSON object with sorted keys.
    using Object = std::map<std::string, Json>;

    Json() = default;
    /// Boolean value.
    explicit Json(bool v) : value_(v) {}
    /// Number value.
    explicit Json(Number v) : value_(std::move(v)) {}
    /// String value.
    explicit Json(std::string v) : value_(std::move(v)) {}
    /// Array value.
    explicit Json(List v) : value_(std::move(v)) {}
    /// Object value.
    explicit Json(Object v) : value_(std::move(v)) {}
    /// True for null.
    bool is_null() const { return std::holds_alternative<std::monostate>(value_); }
    /// True for a boolean.
    bool is_bool() const { return std::holds_alternative<bool>(value_); }
    /// True for a number.
    bool is_number() const { return std::holds_alternative<Number>(value_); }
    /// True for a string.
    bool is_string() const { return std::holds_alternative<std::string>(value_); }
    /// True for an array.
    bool is_array() const { return std::holds_alternative<List>(value_); }
    /// True for an object.
    bool is_object() const { return std::holds_alternative<Object>(value_); }
    /// Number as a double. Throws if not a number.
    double number() const;
    /// Exact signed integer. Throws if not an integer.
    std::int64_t integer() const;
    /// Exact nonnegative integer as size_t.
    std::size_t size_value() const;
    /// Boolean value. Throws if not a boolean.
    bool boolean() const;
    /// String value. Throws if not a string.
    const std::string& str() const;
    /// Array elements. Throws if not an array.
    const List& array() const;
    /// Object members. Throws if not an object.
    const Object& object() const;
    /// True if the object has key.
    bool has(const std::string& key) const;
    /// Member key. Throws if absent.
    const Json& at(const std::string& key) const;
    /// Serialize compactly.
    std::string dump() const;

private:
    std::variant<std::monostate, bool, Number, std::string, List, Object> value_;
};

/// Parse one UTF-8 value. Reject duplicate keys and trailing input.
/// Parsing and typed access throw on invalid input. read_json requires
/// a regular file. Both entry points enforce the 16 MiB input limit.
Json parse_json(std::string_view text);
/// Read and parse a regular JSON file.
Json read_json(const Path& filename);
/// Quote text as a JSON string literal.
std::string quote_json(std::string_view text);
}  // namespace wf::flow
