// SPDX-License-Identifier: Apache-2.0
#include "../native/trace_rotations.hpp"
#include <algorithm>
#include <array>
#include <limits>

int main() {
    using namespace f9trace;
    auto check = [](bool ok) { if (!ok) throw std::runtime_error("rotation or presence regression"); };
    auto rejects = [&](auto call) {
        try { call(); }
        catch (const std::exception&) { return; }
        check(false);
    };
    using Image = std::array<std::uint8_t,8>;
    const Image planes[] = {{0,1,2,3,4,5,6,7}, {2,0,3,1,6,4,7,5},
                            {3,2,1,0,7,6,5,4}, {1,3,0,2,5,7,4,6}};
    int calls=0;
    const auto maps=average_xy(planes[0],2,[&](auto image) {
        check(calls<4 && std::ranges::equal(image,planes[calls]));
        std::vector<float> out(16);
        for (std::size_t i=0; i<8; ++i) {
            out[i]=float(image[i])/32;
            out[8+i]=float(12+calls-image[i])/32;
        }
        check_presence(out,8);
        ++calls;
        return out;
    });
    check(calls==4);
    check_presence(maps,8);
    for (std::size_t i=0; i<8; ++i) {
        check(maps[i]==float(i)/32);
        check(maps[8+i]==(13.5f-float(i))/32);
    }
    for (std::size_t side : {3,4,9}) {
        std::vector<std::uint8_t> ct(side*side*side);
        for (std::size_t i=0; i<ct.size(); ++i) ct[i]=std::uint8_t(i%43);
        const auto oracle=[](auto view) {
            std::vector<float> out(view.size()*2);
            for (std::size_t i=0; i<view.size(); ++i) out[i]=float(view[i])/64;
            return out;
        };
        check(average_xy(ct,side,oracle)==oracle(ct));
        rejects([&]{ average_xy(ct,side+1,oracle); });
    }
    rejects([&]{ check_presence(maps,7); });
    for (float invalid : {-1.f,1.f,2.f,std::numeric_limits<float>::quiet_NaN()}) {
        auto bad=maps;
        bad.back()=invalid;
        rejects([&]{ check_presence(bad,8); });
    }
    rejects([&]{ average_xy(planes[0],2,[](auto) { return std::vector<float>(3); }); });
}
