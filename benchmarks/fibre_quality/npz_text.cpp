#include "quality.hpp"

#include <bit>
#include <charconv>
#include <memory>
#include <zlib.h>

#if __has_include(<minizip/unzip.h>)
#include <minizip/unzip.h>
#else
// Classic MiniZip ABI on machines with only the runtime package.
extern "C" {
using unzFile = void*;
unzFile unzOpen64(const void*);
int unzClose(unzFile);
int unzLocateFile(unzFile, const char*, int);
int unzOpenCurrentFile2(unzFile, int*, int*, int);
int unzReadCurrentFile(unzFile, void*, unsigned);
int unzeof(unzFile);
int unzCloseCurrentFile(unzFile);
}
#endif

namespace fq {
namespace {
// MiniZip stops at the declared size even if DEFLATE has no final block.
void check_deflate(unzFile file, size_t expected) {
    int method;
    require(unzOpenCurrentFile2(file,&method,nullptr,1) == 0 && method == Z_DEFLATED,
            "cannot reopen compressed NPZ metadata");
    z_stream stream{};
    require(inflateInit2(&stream,-MAX_WBITS) == Z_OK,"cannot initialize NPZ inflater");
    std::unique_ptr<z_stream,decltype(&inflateEnd)> cleanup(&stream,inflateEnd);
    Bytef input[16384], output[16384];
    int rc;
    do {
        if (!stream.avail_in) {
            const int n = unzReadCurrentFile(file,input,sizeof input);
            require(n >= 0,"cannot read compressed NPZ metadata");
            stream.next_in = input;
            stream.avail_in = static_cast<uInt>(n);
        }
        stream.next_out = output;
        stream.avail_out = sizeof output;
        rc = inflate(&stream,Z_NO_FLUSH);
        require(stream.total_out <= expected,"oversized NPZ metadata");
    } while (rc == Z_OK);
    require(rc == Z_STREAM_END && stream.total_out == expected && !stream.avail_in &&
            unzReadCurrentFile(file,input,1) == 0 && unzCloseCurrentFile(file) == 0,
            "invalid compressed NPZ metadata");
}

// Match the workflow NPY literal grammar for vectors. Unicode and exact
// 64-bit IDs cannot pass through the workflow's binary64 value conversion.
std::string_view vector_dtype(std::string_view text, size_t count) {
    auto space = [&] { text.remove_prefix(std::min(text.size(),text.find_first_not_of(" \t"))); };
    auto take = [&](std::string_view token) {
        space();
        if (!text.starts_with(token)) return false;
        text.remove_prefix(token.size());
        return true;
    };
    auto quoted = [&] {
        space();
        require(!text.empty() && (text.front() == '\'' || text.front() == '"'),"expected NPY string");
        auto end = text.find(text.front(),1);
        require(end != text.npos,"unterminated NPY string");
        auto s = text.substr(1,end-1);
        text.remove_prefix(end+1);
        return s;
    };
    require(take("{"),"invalid NPY dictionary");
    std::string_view dtype;
    unsigned fields = 0;
    for (int i = 0; i < 3; ++i) {
        require(!i || take(","),"invalid NPY separator");
        auto name = quoted();
        require(take(":"),"invalid NPY key");
        if (name == "descr") {
            dtype = quoted();
            fields |= 1;
        } else if (name == "shape") {
            require(take("(") && take(std::to_string(count)) && take(",") && take(")"),"invalid NPY vector shape");
            fields |= 2;
        } else {
            require(name == "fortran_order" && (take("True") || take("False")),"invalid NPY order");
            fields |= 4;
        }
    }
    take(",");
    require(fields == 7 && take("}"),"invalid or duplicate NPY field");
    space();
    require(text.empty(),"trailing NPY header data");
    return dtype;
}
} // namespace

std::optional<std::vector<std::string>> npz_text(const Path& path, const std::string& key, size_t count) {
    std::unique_ptr<std::remove_pointer_t<unzFile>, decltype(&unzClose)> file(unzOpen64(path.c_str()),unzClose);
    int method;
    require(file && unzLocateFile(file.get(),(key+".npy").c_str(),1) == 0 &&
            unzOpenCurrentFile2(file.get(),&method,nullptr,0) == 0,"cannot open NPZ "+key);
    auto read = [&](char* dst, size_t n) {
        while (n) {
            int got = unzReadCurrentFile(file.get(),dst,static_cast<unsigned>(n));
            require(got > 0,"truncated NPZ "+key);
            n -= got;
            dst += got;
        }
    };
    char prefix[12];
    read(prefix,10);
    require(std::string_view(prefix,6) == "\x93NUMPY" && prefix[6] >= 1 && prefix[6] <= 3 && !prefix[7],
            "invalid NPY metadata header");
    if (prefix[6] > 1) {
        read(prefix+10,2);
        require(!prefix[10] && !prefix[11],"oversized NPY metadata header");
    }
    const size_t size = uint8_t(prefix[8]) + 256u*uint8_t(prefix[9]);
    require(size && size <= 10000 && (size+(prefix[6] == 1 ? 10 : 12))%16 == 0,"invalid NPY header length");
    std::string header(size,' ');
    read(header.data(),size);
    require(header.back() == '\n',"missing NPY header newline");
    header.pop_back();
    auto dtype = vector_dtype(header,count);
    if (dtype == "i8" || dtype == "u8") dtype = dtype == "i8" ? "<i8" : "<u8";
    const auto type = dtype.substr(0,2);
    const bool integer64 = dtype == "<i8" || dtype == ">i8" || dtype == "<u8" || dtype == ">u8";
    if (type != "<U" && type != ">U" && !integer64) return std::nullopt;
    size_t width = 0;
    const auto end = dtype.data()+dtype.size();
    auto parsed = std::from_chars(dtype.data()+2,end,width);
    const size_t limit = integer64 ? 1u<<29 : 1u<<27;
    require(parsed.ec == std::errc{} && parsed.ptr == end && width && width <= limit/std::max<size_t>(1,count),
            "invalid NPY metadata width");
    std::vector<std::string> values(count);
    std::string row(integer64 ? width : width*4,'\0');
    for (auto& value : values) {
        read(row.data(),row.size());
        if (integer64) {
            // Integer identifiers must not pass through binary64.
            uint64_t bits = 0;
            for (size_t i = 0; i < 8; ++i) bits = (bits << 8) | uint8_t(row[type[0] == '<' ? 7-i : i]);
            value = type[1] == 'i' ? std::to_string(std::bit_cast<int64_t>(bits)) : std::to_string(bits);
            continue;
        }
        for (size_t i = 0; i < row.size(); i += 4) {
            uint32_t c = 0;
            for (size_t d = 0; d < 4; ++d)
                c = (c << 8) | uint8_t(row[i+(type == "<U" ? 3-d : d)]);
            require(c <= 0x10ffff && (c < 0xd800 || c > 0xdfff),"invalid Unicode identifier");
            if (c < 128) value += static_cast<char>(c);
            else {
                const unsigned extra = c < 2048 ? 1 : c < 65536 ? 2 : 3;
                value += static_cast<char>((extra == 1 ? 0xc0 : extra == 2 ? 0xe0 : 0xf0) | (c >> (6*extra)));
                for (auto j = extra; j; --j) value += static_cast<char>(0x80 | ((c >> (6*(j-1))) & 63));
            }
        }
        while (!value.empty() && value.back() == '\0') value.pop_back();
    }
    char extra;
    // Classic MiniZip skips the CRC check if any declared bytes remain unread.
    require(unzReadCurrentFile(file.get(),&extra,1) == 0 && unzeof(file.get()) == 1 &&
            unzCloseCurrentFile(file.get()) == 0,"invalid NPZ metadata size or checksum");
    if (method == Z_DEFLATED) check_deflate(file.get(),(prefix[6] == 1 ? 10 : 12)+size+count*row.size());
    return values;
}
} // namespace fq
