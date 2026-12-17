#include "../src/nn/adaptive.hpp"
#include "../src/workflow/sheet_pool.hpp"
#include <atomic>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool ok) { if (!ok) throw std::runtime_error("adaptive regression"); }
}

int main() {
    using namespace wf::nn;
    using namespace wf::flow::host;
    BatchControl fast, small;
    const MemorySample free{960,1000}, busy{160,1000};
    for (int i=0;i<4;++i) {
        fast.observe(1,1,8,free,{860,1000});
        small.observe(1,1,8,busy,{60,1000});
    }
    check(fast.target==2 && small.target==1);
    for (int i=0;i<4;++i) fast.observe(2,1.2,8,free,free);
    check(fast.target==4);
    for (int i=0;i<4;++i) fast.observe(4,4,8,free,free);
    check(fast.target==2 && fast.admit(busy,8)==1);
    BatchControl retry;
    retry.resize(4);
    std::size_t cursor=0;
    retry.process(7,4,[&](std::size_t offset,std::size_t n) {
        check(offset==cursor);
        // Attention and convolution treat runtime errors as unsupported precision.
        // Allocation failures must reach the batch controller with precision intact.
        try {
            if (n>2) throw DeviceExhausted();
        } catch (const std::runtime_error&) {
            throw std::logic_error("allocation failure triggered a precision fallback");
        }
        cursor+=n;
    },[&]{return free;});
    check(cursor==7 && retry.target==2);
    // A later OOM must retry the failed offset without replaying completed windows.
    BatchControl partial;
    partial.resize(4);
    cursor=0;
    bool retried=false;
    partial.process(9,4,[&](std::size_t offset,std::size_t n) {
        check(offset==cursor);
        if (offset==4 && n==4) {
            check(!retried);
            retried=true;
            throw DeviceExhausted();
        }
        cursor+=n;
    },[&]{return free;});
    check(retried && cursor==9 && partial.target==2);
    bool failed=false;
    try {
        retry.process(1,4,[](auto,auto){throw DeviceExhausted();},[&]{return free;});
    } catch (const DeviceExhausted&) { failed=true; }
    check(failed);
    check(sheet_workers("auto",{12,800},20,100,8)==4);
    check(sheet_workers("auto",{12,800},20,100,2)==2);
    check(sheet_workers("1",{12,800},20,100,8)==1);
    std::vector<int> results(100);
    std::size_t next=0;
    std::atomic<unsigned> active{0},peak{0};
    sheet_pool(100,4,false,[&](auto i){check(i==next++);},[&](auto i){
        auto n=++active;
        auto before=peak.load();
        while (before<n && !peak.compare_exchange_weak(before,n)) {}
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        ++results[i];
        --active;
        return true;
    });
    check(peak>1 && peak<=4 && next==100);
    for (auto value:results) check(value==1);
    failed=false;
    try {
        sheet_pool(10,2,false,[](auto){},[](auto i){
            if (i==2) throw std::logic_error("child failed");
            return true;
        });
    } catch (const std::logic_error&) { failed=true; }
    check(failed);
    next=0;
    sheet_pool(10,1,false,[&](auto){++next;},[](auto i){return i!=2;});
    check(next==3);
    std::cout<<"PASS adaptive\n";
}
