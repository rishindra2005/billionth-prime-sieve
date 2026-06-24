/*
 * prime_v4.cpp — optimized byte-sieve for Zen 4/5 AVX-512
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <immintrin.h>
#include <omp.h>

static const uint64_t TARGET = 1000000000ULL;
static const size_t   SW     = (1u<<18);              /* 256 KB segment */
static const uint64_t SODD   = SW;                    /* odd slots per seg = 262144 */

/* Extremely fast AVX-512 zero-byte counting */
static long long count_zeros(const uint8_t *d, uint32_t nodd)
{
    long long c = 0;
    uint32_t i = 0;
    __m512i z = _mm512_setzero_si512();
    for(; i + 64 <= nodd; i += 64) {
        // Load 64 bytes, compare to 0, get 64-bit bitmask
        __m512i v = _mm512_loadu_si512((const void*)(d + i));
        uint64_t mask = _mm512_cmpeq_epi8_mask(v, z);
        c += __builtin_popcountll(mask);
    }
    // Handle remainder
    for(; i < nodd; i++) {
        if(!d[i]) c++;
    }
    return c;
}

static std::vector<uint32_t> make_small(uint64_t lim)
{
    std::vector<uint8_t> c(lim+1,0);
    for(uint64_t i=3;i*i<=lim;i+=2)
        if(!c[i]) for(uint64_t j=i*i;j<=lim;j+=2*i) c[j]=1;
    std::vector<uint32_t> v;
    for(uint64_t i=3;i<=lim;i+=2) if(!c[i]) v.push_back((uint32_t)i);
    return v;
}

/* First odd multiple of p that is >= lo AND >= p*p */
static inline uint64_t first_odd_mult(uint64_t p, uint64_t lo)
{
    uint64_t p2 = p*p;
    uint64_t base = (lo > p2) ? lo : p2;
    uint64_t r = base % p;
    uint64_t st = (r==0) ? base : base+(p-r);
    if(st%2==0) st+=p;
    return st;
}

int main(void)
{
    double dN=TARGET, lgN=log(dN);
    /* Tighter PNT bound saves ~15% overhead. 1e9th prime is ~22.8B, this limit yields ~23.25B */
    uint64_t LIMIT=(uint64_t)(dN*(lgN+log(lgN)-0.5)); 
    uint64_t sqrtL=(uint64_t)sqrt((double)LIMIT)+2;
    auto sp=make_small(sqrtL);
    size_t NP=sp.size();

    const uint64_t F=3ULL;
    long long NS=(long long)((LIMIT-F)/(2*SODD)+1);
    std::vector<long long> scnt(NS,0LL);

#pragma omp parallel
    {
        int tid=omp_get_thread_num(), nthr=omp_get_num_threads();
        long long s0=(long long)tid*NS/nthr;
        long long s1=(long long)(tid+1)*NS/nthr;

        // Byte array instead of bit array
        uint8_t *buf=(uint8_t*)aligned_alloc(64, SW);

        uint64_t lo0=F+(uint64_t)s0*2*SODD;

        std::vector<uint32_t> nxt(NP);
        for(size_t i=0;i<NP;i++){
            uint64_t st=first_odd_mult(sp[i],lo0);
            nxt[i]=(st>=lo0) ? (uint32_t)((st-lo0)/2) : 0;
        }

        size_t bnd=0;
        while(bnd<NP && (uint64_t)sp[bnd]*(uint64_t)sp[bnd]<lo0) bnd++;

        for(long long s=s0;s<s1;s++){
            uint64_t lo=F+(uint64_t)s*2*SODD;
            uint64_t hi=lo+2*SODD; if(hi>LIMIT+2) hi=LIMIT+2;
            uint32_t nodd=(uint32_t)((hi-lo)/2);
            
            memset(buf,0,SW); // Wipe byte segment

            while(bnd<NP && (uint64_t)sp[bnd]*(uint64_t)sp[bnd]<lo){
                uint64_t st=first_odd_mult(sp[bnd],lo);
                nxt[bnd]=(st>=lo)?(uint32_t)((st-lo)/2):0;
                bnd++;
            }

            // Loop A: Using 32-bit ints for inner loop speeds up registers
            for(size_t i=0;i<bnd;i++){
                uint32_t p=sp[i];
                uint32_t slot=nxt[i];
                uint32_t n=nodd;
                for(;slot<n;slot+=p)
                    buf[slot]=1; // Direct byte write (Zero RMW latency)
                nxt[i]=slot-n;          
            }

            // Loop B
            for(size_t i=bnd;i<NP;i++){
                uint64_t p=sp[i];
                uint64_t p2=p*p;
                if(p2>=hi) break;          
                uint32_t slot=(uint32_t)((p2-lo)/2);   
                uint32_t pp=(uint32_t)p;
                uint32_t n=nodd;
                for(;slot<n;slot+=pp)
                    buf[slot]=1;
            }

            scnt[s]=count_zeros(buf,nodd);
        }
        free(buf);
    }

    // Accumulate target
    long long running=1, tgt=-1;
    for(long long s=0;s<NS;s++){
        if(running+scnt[s]>=(long long)TARGET){tgt=s;break;}
        running+=scnt[s];
    }
    if(tgt<0){fprintf(stderr,"LIMIT too small\n");return 1;}

    // Target re-sieve
    uint64_t lo=F+(uint64_t)tgt*2*SODD;
    uint64_t hi=lo+2*SODD; if(hi>LIMIT+2) hi=LIMIT+2;
    uint32_t nodd=(uint32_t)((hi-lo)/2);
    uint8_t *buf=(uint8_t*)aligned_alloc(64,SW);
    memset(buf,0,SW);

    for(size_t i=0;i<NP;i++){
        uint64_t p=sp[i];
        uint64_t st=first_odd_mult(p,lo);
        if(st>=hi) break;
        uint32_t slot=(uint32_t)((st-lo)/2);
        uint32_t pp=(uint32_t)p;
        for(;slot<nodd;slot+=pp){
            buf[slot]=1;
        }
    }

    long long need=(long long)TARGET-running, found=0;
    uint64_t answer=0;
    for(uint32_t w=0;w<nodd&&found<need;w++){
        if(!buf[w]){
            found++;
            if(found==need) answer=lo+2ULL*w;
        }
    }
    free(buf);
    printf("The %llu-th prime is: %llu\n",(unsigned long long)TARGET,(unsigned long long)answer);
    return 0;
}