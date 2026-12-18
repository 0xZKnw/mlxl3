// SPDX-License-Identifier: GPL-3.0-or-later
#include <cstdint>
struct Expert { uint32_t up, down, in1, out1, in2, out2, k, pad; };
#include "reader.hpp" // Pre-02 header parser from 025bb0ef
#include "reference.hpp"
#include <numeric>
#include <random>
#include <chrono>
#include <cstdio>

using Batch = int(const char*, int, int, uint32_t, uint32_t, const uint32_t*,
                  const uint16_t*, const uint32_t*, const float*, float*) noexcept;
extern "C" Batch nano_batch_baseline;
extern "C" Batch nano_batch;

static void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

struct File {
    int fd;
    ~File() { if (fd >= 0) close(fd); }
};

static void run(const char* file, bool measure) {
    File shard{open(file,O_RDONLY)};
    check(shard.fd >= 0,"open shard");
    std::array<Expert,512> experts{};
    size_t mapped=readShard(shard.fd,5,experts.data());
    struct stat st{};
    check(!fstat(shard.fd,&st) && st.st_size>16 && st.st_size<=UINT32_MAX &&
          size_t(st.st_size)<=mapped,"size");
    size_t bytes=st.st_size;
    std::array<uint32_t,512*8> records;
    static_assert(sizeof(records)==sizeof(experts));
    memcpy(records.data(),experts.data(),sizeof(records));
    NSString* source=[NSString stringWithContentsOfFile:@"nano.metal"
                         encoding:NSUTF8StringEncoding error:nullptr];
    check(source.length>0,"shader");
    auto shader=source.UTF8String;
    std::vector<uint8_t> data(bytes);
    check(pread(shard.fd,data.data(),bytes,0)==ssize_t(bytes),"short read");
    for (unsigned n : {128u,986u,1916u}) {
        for (unsigned pool : {32u,128u}) {
            std::vector<__fp16> input(n*768);
            std::vector<uint32_t> selected(n*10);
            std::vector<float> weights(n*10),y(n*768);
            std::mt19937 gen(20261218);
            std::uniform_real_distribution<float> rand(-1.f,1.f);
            for (auto& f:input) f=rand(gen);
            std::array<unsigned,512> order;
            std::iota(order.begin(), order.end(), 0);
            std::shuffle(order.begin(),order.end(),gen);
            for (unsigned k : {1,2}) {
                auto i=std::find_if(order.begin()+k-1,order.end(),
                    [&](auto e) {return experts[e].k==k;});
                check(i!=order.end(),"missing K");
                std::iter_swap(order.begin()+k-1,i);
            }
            for (unsigned r=0;r<n;++r) {
                if (r) std::shuffle(order.begin(),order.begin()+pool,gen);
                float sum=0;
                for (unsigned j=0;j<10;++j) {
                    selected[r*10+j]=order[j];
                    weights[r*10+j]=1.01f+rand(gen);
                    sum+=weights[r*10+j];
                }
                for (unsigned j=0;j<10;++j) weights[r*10+j] *= 3.16f/sum;
            }
            std::vector<uint16_t> bits(input.size());
            memcpy(bits.data(),input.data(),bits.size()*2);
            auto cpu=cpuToken(data.data(),experts.data(),input.data(),selected.data(),weights.data());
            auto dispatch=[&](bool trial){
                std::fill(y.begin(),y.end(),NAN);
                auto fn=trial?nano_batch:nano_batch_baseline;
                auto start=std::chrono::steady_clock::now();
                int rc=fn(shader,shard.fd,5,n,uint32_t(bytes),records.data(),
                          bits.data(),selected.data(),weights.data(),y.data());
                double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                check(!rc && std::isfinite(ms) && ms>0,"batch failure");
                check(y.size()==n*768 && std::all_of(y.begin(),y.end(),[](float v){return std::isfinite(v);}),"invalid values");
                return ms;
            };
            dispatch(false);
            auto ref=y;
            auto exact=[&](){check(memcmp(ref.data(),y.data(),ref.size()*4)==0,"bit mismatch");};
            dispatch(true);
            exact();
            double diff=0,norm=0,peak=0,err=0;
            check(cpu.size()==768,"empty CPU oracle");
            for (size_t i=0;i<cpu.size();++i) {
                double v=cpu[i],delta=y[i]-v;
                diff+=delta*delta;norm+=v*v;
                peak=std::max(peak,std::abs(v));err=std::max(err,std::abs(delta));
            }
            check(norm>0 && std::sqrt(diff/norm)<=.005 && err<=.01*peak,"CPU error");
            printf("verified %u %u %zu %.8g %.8g\n",n,pool,y.size(),std::sqrt(diff/norm),err/peak);
            if (!measure) continue;
            for (int pair=0;pair<12;++pair) {
                for (int arm=0;arm<2;++arm) {
                    bool trial=(pair%2)!=arm;
                    double ms=dispatch(trial);
                    exact();
                    printf("time %u %u %d %c %.8f\n",n,pool,pair,trial?'B':'A',ms);
                }
            }
        }
    }
    puts("complete");
}

int main(int argc,char** argv) {
    @autoreleasepool {
        setbuf(stdout,nullptr);
        alarm(90);
        try {
            check(argc==3 && (!strcmp(argv[2],"check") || !strcmp(argv[2],"measure")), "arguments");
            run(argv[1],!strcmp(argv[2],"measure"));
            return 0;
        } catch (const std::exception& e) {
            fprintf(stderr,"failed: %s\n",e.what());
            return 1;
        }
    }
}
