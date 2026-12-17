#include "pth.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <openssl/evp.h>
#include <stdexcept>

namespace wf::nn {
namespace {

using U8 = unsigned char;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("checkpoint: ") + what);
}

struct File {
    using Hash = std::array<U8, 32>;
    static constexpr std::uint64_t block = 1 << 22;
    std::vector<Hash> hashes;
    std::vector<U8> cache;
    std::uint64_t cached_at = std::numeric_limits<std::uint64_t>::max();
    static Hash hash(const std::vector<U8>& data) {
        Hash result{};
        unsigned length = 0;
        require(EVP_Digest(data.data(), data.size(), result.data(), &length, EVP_sha256(), nullptr) == 1 &&
                length == result.size(), "block digest failed");
        return result;
    }
    std::ifstream in;
    std::uint64_t size = 0;
    explicit File(const std::filesystem::path& path) : in(path, std::ios::binary) {
        require(bool(in), "cannot open the file");
        in.seekg(0, std::ios::end);
        const auto pos = in.tellg();
        require(pos >= 0, "cannot size the file");
        size = static_cast<std::uint64_t>(pos);
    }
    std::vector<U8> raw(std::uint64_t at, std::uint64_t count) {
        require(at <= size && count <= size-at, "truncated archive");
        std::vector<U8> out(count);
        in.seekg(std::streamoff(at));
        in.read(reinterpret_cast<char*>(out.data()), std::streamsize(count));
        require(bool(in), "cannot read the file");
        return out;
    }
    // The open file may still be modified through another descriptor. Admit
    // only blocks from the exact byte stream used to compute the trusted pin.
    std::vector<U8> read(std::uint64_t at, std::uint64_t count) {
        require(at <= size && count <= size-at, "truncated archive");
        std::vector<U8> out(count);
        for (std::uint64_t done = 0; done < count;) {
            const auto offset = (at+done)%block;
            const auto start = at+done-offset;
            if (start != cached_at) {
                cache = raw(start, std::min(block, size-start));
                require(hash(cache) == hashes.at(start/block), "checkpoint changed after authentication");
                cached_at = start;
            }
            const auto n = std::min(count-done, block-offset);
            std::memcpy(out.data()+done, cache.data()+offset, n);
            done += n;
        }
        return out;
    }
};

std::uint64_t le(const U8* p, int bytes) {
    std::uint64_t v = 0;
    for (int i = bytes; i--;) v = v << 8 | p[i];
    return v;
}

std::string digest(File& file) {
    std::unique_ptr<EVP_MD_CTX, void (*)(EVP_MD_CTX*)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(ctx && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) == 1, "digest failed");
    for (std::uint64_t at = 0; at < file.size;) {
        const auto part = file.raw(at, std::min(File::block, file.size-at));
        file.hashes.push_back(File::hash(part));
        require(EVP_DigestUpdate(ctx.get(), part.data(), part.size()) == 1, "digest failed");
        at += part.size();
    }
    U8 raw[32];
    unsigned n = 0;
    require(EVP_DigestFinal_ex(ctx.get(), raw, &n) == 1 && n == 32, "digest failed");
    std::string text;
    for (U8 b : raw) {
        text += "0123456789abcdef"[b >> 4];
        text += "0123456789abcdef"[b & 15];
    }
    return text;
}

// Stored members of the archive: name -> (offset of the data, size).
std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> members(File& file) {
    require(file.size >= 22, "not a zip archive");
    const std::uint64_t tail = std::min<std::uint64_t>(file.size, 65557);
    const auto end = file.read(file.size-tail, tail);
    std::size_t at = end.size();
    for (std::size_t i = end.size()-22+1; i--;)
        if (le(&end[i], 4) == 0x06054b50) { at = i; break; }
    require(at < end.size(), "not a zip archive");
    std::uint64_t count = le(&end[at+10], 2), size = le(&end[at+12], 4), start = le(&end[at+16], 4);
    if (count == 0xffff || size == 0xffffffff || start == 0xffffffff) {
        require(at >= 20 && le(&end[at-20], 4) == 0x07064b50, "invalid zip64 archive");
        const auto record = file.read(le(&end[at-12], 8), 56);
        require(le(record.data(), 4) == 0x06064b50, "invalid zip64 archive");
        count = le(&record[32], 8), size = le(&record[40], 8), start = le(&record[48], 8);
    }
    require(count <= (std::uint64_t(1) << 20) && size <= (std::uint64_t(1) << 28), "zip directory too large");
    const auto dir = file.read(start, size);
    std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> out;
    std::size_t p = 0;
    for (std::uint64_t i = 0; i < count; ++i) {
        require(p <= dir.size() && dir.size()-p >= 46 && le(&dir[p], 4) == 0x02014b50, "invalid zip directory");
        const auto method = le(&dir[p+10], 2);
        std::uint64_t packed = le(&dir[p+20], 4), plain = le(&dir[p+24], 4), local = le(&dir[p+42], 4);
        const std::size_t name = le(&dir[p+28], 2), extra = le(&dir[p+30], 2), comment = le(&dir[p+32], 2);
        require(name <= dir.size()-p-46 && extra <= dir.size()-p-46-name &&
                comment <= dir.size()-p-46-name-extra, "invalid zip directory");
        for (std::size_t e = p+46+name; e+4 <= p+46+name+extra;) {
            const std::size_t id = le(&dir[e], 2), length = le(&dir[e+2], 2);
            require(length <= (p+46+name+extra)-(e+4), "invalid zip directory");
            if (id == 1) {
                std::size_t q = e+4;
                for (auto* field : {&plain, &packed, &local})
                    if (*field == 0xffffffff) {
                        require(q+8 <= e+4+length, "invalid zip64 entry");
                        *field = le(&dir[q], 8);
                        q += 8;
                    }
            }
            e += 4+length;
        }
        require(method == 0 && packed == plain, "compressed archives are not supported");
        const auto head = file.read(local, 30);
        require(le(head.data(), 4) == 0x04034b50, "invalid zip entry");
        const std::uint64_t extra_head = 30 + le(&head[26], 2) + le(&head[28], 2);
        require(local <= file.size && extra_head <= file.size - local, "truncated archive");
        const std::uint64_t data = local + extra_head;
        require(plain <= file.size - data, "truncated archive");
        out[std::string(reinterpret_cast<const char*>(&dir[p+46]), name)] = {data, plain};
        p += 46+name+extra+comment;
    }
    return out;
}

// A pickle value. Only data is built; a global is a name and a call is opaque.
struct Value;
using Ref = std::shared_ptr<Value>;
struct Value {
    enum Kind { None, Bool, Int, Float, Text, Sequence, Dict, Global, Storage, Tensor, Opaque } kind = None;
    long long whole = 0;
    double real = 0;
    std::string text;                         // Text, Global name, Storage key
    std::vector<Ref> items;                   // Sequence; Tensor: storage
    std::vector<std::pair<Ref, Ref>> pairs;   // Dict
    std::vector<std::size_t> shape, stride;   // Tensor
    std::string type;                         // Storage element type
};

Ref make(Value::Kind kind) {
    auto v = std::make_shared<Value>();
    v->kind = kind;
    return v;
}

Ref unpickle(const std::vector<U8>& s) {
    std::vector<Ref> stack;
    std::vector<std::size_t> marks;
    std::map<std::uint64_t, Ref> memo;
    std::size_t p = 0;
    const auto take = [&](std::size_t n) {
        require(n <= s.size()-p, "truncated pickle");
        p += n;
        return &s[p-n];
    };
    const auto pop = [&] {
        require(!stack.empty(), "invalid pickle");
        auto v = stack.back();
        stack.pop_back();
        return v;
    };
    const auto top = [&]() -> Ref& {
        require(!stack.empty(), "invalid pickle");
        return stack.back();
    };
    const auto since_mark = [&] {
        require(!marks.empty() && marks.back() <= stack.size(), "invalid pickle");
        std::vector<Ref> out(stack.begin()+std::ptrdiff_t(marks.back()), stack.end());
        stack.resize(marks.back());
        marks.pop_back();
        return out;
    };
    const auto text = [&](std::size_t n) {
        auto v = make(Value::Text);
        const auto* bytes = take(n);
        v->text.assign(reinterpret_cast<const char*>(bytes), n);
        require(stack.size() < (std::size_t(1) << 22), "pickle stack overflow");
        stack.push_back(v);
    };
    const auto whole = [&](long long x) {
        auto v = make(Value::Int);
        v->whole = x;
        require(stack.size() < (std::size_t(1) << 22), "pickle stack overflow");
        stack.push_back(v);
    };
    const auto line = [&] {
        std::string out;
        for (;;) {
            const char c = char(*take(1));
            if (c == '\n') return out;
            require(out.size() < (std::size_t(1) << 20), "pickle line too long");
            out += c;
        }
    };
    const auto sequence = [&](std::vector<Ref> items) {
        auto v = make(Value::Sequence);
        v->items = std::move(items);
        require(stack.size() < (std::size_t(1) << 22), "pickle stack overflow");
        stack.push_back(v);
    };
    const auto call = [&](const Ref& function, const Ref& args) {
        require(args->kind == Value::Sequence, "invalid pickle");
        const auto& a = args->items;
        const std::string name = function->kind == Value::Global ? function->text : "";
        if (name == "collections OrderedDict" && a.empty()) return make(Value::Dict);
        if (name == "torch._utils _rebuild_parameter" && !a.empty()) return a[0];
        if (name == "torch._utils _rebuild_tensor_v2" && a.size() >= 4 && a[0]->kind == Value::Storage &&
            a[1]->kind == Value::Int && a[2]->kind == Value::Sequence && a[3]->kind == Value::Sequence) {
            auto v = make(Value::Tensor);
            v->items = {a[0]};
            require(a[1]->whole >= 0, "invalid tensor");
            v->whole = a[1]->whole;
            for (const auto* list : {&a[2]->items, &a[3]->items})
                for (const auto& n : *list) {
                    require(n->kind == Value::Int && n->whole >= 0, "invalid tensor");
                    (list == &a[2]->items ? v->shape : v->stride).push_back(std::size_t(n->whole));
                }
            return v;
        }
        return make(Value::Opaque);
    };
    for (std::size_t steps = 0;; ++steps) {
        require(steps < (std::size_t(1) << 28), "invalid pickle");
        require(stack.size() <= (std::size_t(1) << 22) && marks.size() <= (std::size_t(1) << 22) &&
                memo.size() <= (std::size_t(1) << 22), "invalid pickle");
        const U8 op = *take(1);
        switch (op) {
        case 0x80: take(1); break;                                   // PROTO
        case 0x95: take(8); break;                                   // FRAME
        case '.': require(stack.size() == 1, "invalid pickle"); return stack[0];
        case '(': marks.push_back(stack.size()); break;
        case 'N': stack.push_back(make(Value::None)); break;
        case 0x88: case 0x89: { auto v = make(Value::Bool); v->whole = op == 0x88; stack.push_back(v); break; }
        case 'K': whole(*take(1)); break;
        case 'M': whole((long long)le(take(2), 2)); break;
        case 'J': whole(std::int32_t(le(take(4), 4))); break;
        case 0x8a: case 0x8b: {
            const std::size_t n = op == 0x8a ? *take(1) : le(take(4), 4);
            require(n <= 8, "integer out of range");
            const auto* b = take(n);
            std::uint64_t x = n ? le(b, int(n)) : 0;
            if (n && n < 8 && (b[n-1] & 0x80)) x |= ~std::uint64_t(0) << (8*n);
            whole((long long)x);
            break;
        }
        case 'I': case 'L': {
            auto t = line();
            if (t == "01" || t == "00") { auto v = make(Value::Bool); v->whole = t == "01"; stack.push_back(v); break; }
            if (!t.empty() && t.back() == 'L') t.pop_back();
            whole(std::stoll(t));
            break;
        }
        case 'G': {
            const auto* b = take(8);
            std::uint64_t x = 0;
            for (int i = 0; i < 8; ++i) x = x << 8 | b[i];
            auto v = make(Value::Float);
            std::memcpy(&v->real, &x, 8);
            stack.push_back(v);
            break;
        }
        case 'F': {
            auto v = make(Value::Float);
            const auto text = line();
            std::size_t used = 0;
            v->real = std::stod(text, &used);
            require(used == text.size(), "invalid floating-point literal");
            stack.push_back(v);
            break;
        }
        case 'X': case 'B': case 'T': text(le(take(4), 4)); break;
        case 0x8c: case 'U': case 'C': text(*take(1)); break;
        case 0x8d: case 0x8e: text(le(take(8), 8)); break;
        case 'V': { auto v = make(Value::Text); v->text = line(); stack.push_back(v); break; }
        case ')': sequence({}); break;
        case ']': sequence({}); break;
        case 0x8f: sequence({}); break;                              // EMPTY_SET
        case '}': stack.push_back(make(Value::Dict)); break;
        case 't': case 'l': case 0x91: sequence(since_mark()); break;
        case 0x85: { auto a = pop(); sequence({a}); break; }
        case 0x86: { auto b = pop(), a = pop(); sequence({a, b}); break; }
        case 0x87: { auto c = pop(), b = pop(), a = pop(); sequence({a, b, c}); break; }
        case 'd': {
            auto items = since_mark();
            require(items.size()%2 == 0, "invalid pickle");
            auto v = make(Value::Dict);
            for (std::size_t i = 0; i < items.size(); i += 2) v->pairs.push_back({items[i], items[i+1]});
            stack.push_back(v);
            break;
        }
        case 'c': {
            auto v = make(Value::Global);
            v->text = line();
            v->text += " " + line();
            stack.push_back(v);
            break;
        }
        case 0x93: {
            auto name = pop(), module = pop();
            require(name->kind == Value::Text && module->kind == Value::Text, "invalid pickle");
            auto v = make(Value::Global);
            v->text = module->text + " " + name->text;
            stack.push_back(v);
            break;
        }
        case 'q': memo[*take(1)] = top(); break;
        case 'r': memo[le(take(4), 4)] = top(); break;
        case 0x94: { const auto n = memo.size(); memo[n] = top(); break; }
        case 'h': case 'j': {
            const auto it = memo.find(op == 'h' ? *take(1) : le(take(4), 4));
            require(it != memo.end(), "invalid pickle");
            stack.push_back(it->second);
            break;
        }
        case 'R': { auto args = pop(), function = pop(); stack.push_back(call(function, args)); break; }
        case 0x81: { pop(); pop(); stack.push_back(make(Value::Opaque)); break; }
        case 0x92: { pop(); pop(); pop(); stack.push_back(make(Value::Opaque)); break; }
        case 'b': pop(); top(); break;                               // BUILD: the state is not data here
        case 'Q': {
            auto id = pop();
            auto v = make(Value::Opaque);
            if (id->kind == Value::Sequence && id->items.size() >= 3 && id->items[0]->kind == Value::Text &&
                id->items[0]->text == "storage" && id->items[1]->kind == Value::Global &&
                id->items[2]->kind == Value::Text) {
                v = make(Value::Storage);
                v->type = id->items[1]->text;
                v->text = id->items[2]->text;
            }
            stack.push_back(v);
            break;
        }
        case 's': {
            auto value = pop(), key = pop();
            if (top()->kind == Value::Dict) top()->pairs.push_back({key, value});
            break;
        }
        case 'u': {
            auto items = since_mark();
            require(items.size()%2 == 0, "invalid pickle");
            if (top()->kind == Value::Dict)
                for (std::size_t i = 0; i < items.size(); i += 2) top()->pairs.push_back({items[i], items[i+1]});
            break;
        }
        case 'a': { auto v = pop(); if (top()->kind == Value::Sequence) top()->items.push_back(v); break; }
        case 'e': case 0x90: {
            auto items = since_mark();
            if (top()->kind == Value::Sequence)
                top()->items.insert(top()->items.end(), items.begin(), items.end());
            break;
        }
        case '0': pop(); break;
        case '2': stack.push_back(top()); break;
        default: require(false, "unsupported pickle operation");
        }
    }
}

float half_value(std::uint16_t h) {
    const int exponent = h >> 10 & 31, mantissa = h & 1023;
    std::uint32_t bits = std::uint32_t(h & 0x8000) << 16;
    if (exponent == 31) bits |= 0x7f800000u | std::uint32_t(mantissa) << 13;
    else if (exponent) bits |= std::uint32_t(exponent+112) << 23 | std::uint32_t(mantissa) << 13;
    else if (mantissa) {
        int e = 113, m = mantissa;
        while (!(m & 1024)) { m <<= 1; --e; }
        bits |= std::uint32_t(e) << 23 | std::uint32_t(m & 1023) << 13;
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

} // namespace

Checkpoint read_checkpoint(const std::filesystem::path& path,
                           const std::function<bool(const std::string&)>& wanted,
                           const std::function<void(const Checkpoint&)>& authenticate) {
    File file(path);
    Checkpoint out;
    out.sha256 = digest(file);
    if (authenticate) authenticate(out);
    const auto entries = members(file);
    std::string root;
    for (const auto& [name, where] : entries)
        if (name.size() >= 8 && name.compare(name.size()-8, 8, "data.pkl") == 0 &&
            (name.size() == 8 || name[name.size()-9] == '/')) {
            require(root.empty(), "more than one pickle");
            root = name.substr(0, name.size()-8);
            require(where.second <= (std::uint64_t(1) << 30), "pickle too large");
        }
    require(entries.count(root+"data.pkl"), "no pickle in the archive");
    if (const auto order = entries.find(root+"byteorder"); order != entries.end()) {
        const auto text = file.read(order->second.first, order->second.second);
        require(std::string(text.begin(), text.end()) == "little", "big-endian archive");
    }
    const auto pickle = entries.at(root+"data.pkl");
    const Ref tree = unpickle(file.read(pickle.first, pickle.second));
    std::size_t leaves = 0;
    const std::function<void(const Ref&, const std::string&, int)> walk = [&](const Ref& v, const std::string& name, int depth) {
        require(depth < 64 && ++leaves < (std::size_t(1) << 24), "checkpoint too deep");
        if (name.starts_with("cfg/") && v->kind != Value::Text && v->kind != Value::Bool &&
            v->kind != Value::Int && v->kind != Value::Float)
            out.nonscalar_config.insert(name);
        const auto child = [&](const std::string& key) { return name.empty() ? key : name+"/"+key; };
        switch (v->kind) {
        case Value::Dict:
            for (const auto& [key, value] : v->pairs)
                if (key->kind == Value::Text) walk(value, child(key->text), depth+1);
                else if (key->kind == Value::Int) walk(value, child(std::to_string(key->whole)), depth+1);
            break;
        case Value::Sequence:
            for (std::size_t i = 0; i < v->items.size(); ++i) walk(v->items[i], child(std::to_string(i)), depth+1);
            break;
        case Value::Bool: out.scalars[name] = v->whole ? "true" : "false"; break;
        case Value::Int: out.scalars[name] = std::to_string(v->whole); break;
        case Value::Float: {
            char buffer[64];
            const auto result = std::to_chars(buffer, buffer + sizeof buffer, v->real);
            require(result.ec == std::errc{}, "cannot encode scalar");
            out.scalars[name].assign(buffer, result.ptr);
            break;
        }
        case Value::Text: out.scalars[name] = v->text; break;
        case Value::Tensor: {
            if (!wanted(name)) break;
            const auto& storage = *v->items[0];
            std::size_t count = 1, step = 1, reach = 0;
            bool contiguous = true;
            require(v->shape.size() == v->stride.size() && v->shape.size() <= 8, "invalid tensor");
            for (std::size_t i = v->shape.size(); i--;) {
                require(v->shape[i] <= (std::size_t(1) << 40) && v->stride[i] <= (std::size_t(1) << 40),
                        "invalid tensor");
                if (v->shape[i] > 1 && v->stride[i] != step) contiguous = false;
                if (v->shape[i] != 0) {
                    const std::size_t max_extent = std::numeric_limits<std::size_t>::max() - reach;
                    require(!v->stride[i] || v->shape[i] - 1 <= max_extent / v->stride[i], "invalid tensor");
                    reach += (v->shape[i] - 1) * v->stride[i];
                }
                require(v->shape[i] <= (std::size_t(1) << 40) / std::max<std::size_t>(count, 1), "invalid tensor");
                count *= v->shape[i];
                if (v->shape[i] == 0) step = 0;
                else {
                    require(v->shape[i] <= std::numeric_limits<std::size_t>::max() / std::max<std::size_t>(step, 1),
                            "invalid tensor");
                    step *= v->shape[i];
                }
            }
            static const std::map<std::string, std::pair<int, char>> types{
                {"torch FloatStorage", {4, 'f'}}, {"torch DoubleStorage", {8, 'd'}}, {"torch HalfStorage", {2, 'h'}},
                {"torch BFloat16Storage", {2, 'b'}}, {"torch LongStorage", {8, 'l'}}, {"torch IntStorage", {4, 'i'}}};
            const auto type = types.find(storage.type);
            require(type != types.end(), "unsupported tensor type");
            const auto member = entries.find(root+"data/"+storage.text);
            require(member != entries.end(), "tensor data is missing");
            const std::uint64_t width = static_cast<std::uint64_t>(type->second.first);
            const std::uint64_t elem_offset = static_cast<std::uint64_t>(v->whole);
            require(count <= (std::size_t(1) << 32), "tensor data is short");
            require(elem_offset <= member->second.second / width, "tensor data is short");
            const std::uint64_t first = elem_offset * width;
            const std::uint64_t remaining = member->second.second - first;
            require(!count || static_cast<std::uint64_t>(reach) < remaining / width, "tensor data is short");
            const std::uint64_t span = count ? (static_cast<std::uint64_t>(reach) + 1ULL) * width : 0ULL;
            const auto raw = file.read(member->second.first+first, span);
            Array array;
            array.shape = v->shape;
            array.data.resize(count);
            std::vector<std::size_t> index(v->shape.size(), 0);
            for (std::size_t i = 0; i < count; ++i) {
                std::size_t at = i;
                if (!contiguous) {
                    at = 0;
                    for (std::size_t k = 0; k < index.size(); ++k) at += index[k]*v->stride[k];
                    for (std::size_t k = index.size(); k--;) {
                        if (++index[k] < v->shape[k]) break;
                        index[k] = 0;
                    }
                }
                const U8* b = &raw[at*width];
                switch (type->second.second) {
                case 'f': std::memcpy(&array.data[i], b, 4); break;
                case 'd': { double x = 0.0; std::memcpy(&x, b, 8); array.data[i] = float(x); break; }
                case 'h': array.data[i] = half_value(std::uint16_t(le(b, 2))); break;
                case 'b': { const std::uint32_t bits = std::uint32_t(le(b, 2)) << 16; std::memcpy(&array.data[i], &bits, 4); break; }
                case 'l': array.data[i] = float((long long)le(b, 8)); break;
                default: array.data[i] = float(std::int32_t(le(b, 4)));
                }
            }
            out.tensors[name] = std::move(array);
            break;
        }
        default: break;
        }
    };
    walk(tree, "", 0);
    return out;
}

} // namespace wf::nn
