#pragma once
#include "wf/pipeline.hpp"
#include "wf/json.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace wf::flow::winding_pages {
inline constexpr std::size_t width=2048;
inline constexpr std::size_t maximum=1U<<20;
inline Path name(const Path& dir,bool input,std::size_t i) {
    return dir/((input ? "windows-" : "signed-tiles-")+std::to_string(i)+".json");
}
inline std::size_t page_count(const Json& root) {
    std::size_t n;
    try { n=root.at("count").size_value(); }
    catch (const std::invalid_argument& e) { throw std::invalid_argument(std::string("count: ")+e.what()); }
    if (!root.at("pages").is_array()) throw std::invalid_argument("expected pages array");
    const auto& hashes=root.at("pages").array();
    if (!n || n>maximum || hashes.size()!=(n+width-1)/width)
        throw std::invalid_argument("invalid winding pages or count");
    for (std::size_t i=0;i<hashes.size();++i)
        if (!hashes[i].is_string())
            throw std::invalid_argument("invalid winding pages["+std::to_string(i)+"]");
    return hashes.size();
}
// The root fixes order and page boundaries. Never resolve user-supplied paths.
template<class Visit>
void visit(const Json& root,const Path& dir,bool input,Visit consume) {
    page_count(root);
    const auto n=root.at("count").size_value();
    const auto& hashes=root.at("pages").array();
    for (std::size_t i=0;i<hashes.size();++i) {
        const auto path=name(dir,input,i);
        const auto& expected=hashes[i].str();
        if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(path)) ||
            std::filesystem::file_size(path)>(16U<<20))
            throw std::invalid_argument("invalid winding page file");
        const auto page=read_json(path);
        if (page.array().size()!=std::min(width,n-i*width) || file_hash(path)!=expected)
            throw std::invalid_argument("invalid winding page length or checksum");
        consume(path,expected,page.array());
    }
}
// Read a large legacy PLAN.json one object at a time. The framing scanner
// copies every byte outside the windows array to the existing strict parser.
// Each array element is validated separately with that same parser.
template<class Visit>
Json legacy(const Path& path, Visit append) {
    std::ifstream in(path,std::ios::binary);
    if (!in || std::filesystem::file_size(path)>(256U<<20))
        throw std::invalid_argument("invalid large winding plan");
    const auto next=[&]() {
        char c=0;
        if (!in.get(c)) throw std::invalid_argument("truncated winding plan");
        return c;
    };
    const auto space=[&]() {
        while (in.peek()==' ' || in.peek()=='\t' || in.peek()=='\r' || in.peek()=='\n') in.get();
    };
    const auto push=[](std::string& out,char c) {
        if (out.size()>=(16U<<20)) throw std::invalid_argument("oversized winding metadata");
        out+=c;
    };
    const auto quoted=[&](std::string& out) {
        for (;;) {
            const char c=next();
            push(out,c);
            if (c=='"') return;
            if (c=='\\') push(out,next());
        }
    };
    std::string header;
    int depth=0;
    for (;;) {
        const char c=next();
        push(header,c);
        if (c=='{' || c=='[') ++depth;
        if (c=='}' || c==']') --depth;
        if (c!='"') continue;
        const auto at=header.size()-1;
        quoted(header);
        if (depth!=1 || header.compare(at,std::string::npos,"\"windows\"")!=0) continue;
        space();
        if (in.peek()!=':') continue;
        in.get();
        space();
        if (next()!='[') throw std::invalid_argument("expected winding window list");
        header+=":[]";
        break;
    }
    std::size_t count=0;
    for (;;) {
        space();
        if (++count>maximum || next()!='{') throw std::invalid_argument("invalid winding window list");
        std::string item="{";
        int braces=1;
        while (braces) {
            const char c=next();
            push(item,c);
            if (c=='"') quoted(item);
            if (c=='{') ++braces;
            if (c=='}') --braces;
        }
        append(parse_json(item));
        space();
        const auto delimiter=next();
        if (delimiter==']') break;
        if (delimiter!=',') throw std::invalid_argument("expected winding window delimiter");
    }
    char c=0;
    while (in.get(c)) push(header,c);
    if (!in.eof() || in.bad()) throw std::invalid_argument("cannot read winding plan");
    return parse_json(header);
}
}
