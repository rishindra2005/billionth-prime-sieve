/*
 * prime_v3.cpp — correct + fast segmented sieve for the 1e9-th prime
 *
 * Core idea:
 *  - Odd-only bit sieve, segment = 512 KB → fits Zen 5 L2
 *  - next[i]: running slot offset per prime, carried across segments
 *             → no division per segment, just modular advance
 *  - Two loops per segment:
 *      Loop A (i < boundary): primes where p²<lo_of_first_segment_in_stripe
 *             → nxt[i] is valid, inner loop runs from nxt[i]
 *      Loop B (i >= boundary): primes where p²>=lo; only mark if p²<hi
 *             → start slot = (p²-lo)/2; if p²>=hi, skip (no composite in seg)
 *  - boundary advances each segment as more primes satisfy p²<lo
 *  - Static thread stripes: each thread manages its own nxt[] independently
 *  - AVX-512 VPOPCNT with inline XOR invert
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
static const size_t   SW     = (1u<<16);               /* 512 KB in uint64_t */
static const uint64_t SODD   = (uint64_t)SW*64ULL;    /* odd slots per seg  */

static long long popcount_inv(const uint64_t *d, uint64_t nodd)
{
    size_t fw = nodd/64;
    uint64_t rem = nodd%64;
    __m512i acc = _mm512_setzero_si512();
    size_t i=0;
    for(;i+8<=fw;i+=8){
        __m512i v=_mm512_loadu_si512(d+i);
        acc=_mm512_add_epi64(acc,_mm512_popcnt_epi64(
            _mm512_xor_si512(v,_mm512_set1_epi64(-1LL))));
    }
    uint64_t L[8]; _mm512_storeu_si512(L,acc);
    long long c=0; for(int k=0;k<8;k++) c+=(long long)L[k];
    for(;i<fw;i++) c+=__builtin_popcountll(~d[i]);
    if(rem) c+=__builtin_popcountll((~d[fw])&((1ULL<<rem)-1));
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
    /* round up to multiple of p */
    uint64_t r = base % p;
    uint64_t st = (r==0) ? base : base+(p-r);
    if(st%2==0) st+=p;
    return st;
}

int main(void)
{
    double dN=TARGET, lgN=log(dN);
    uint64_t LIMIT=(uint64_t)(dN*(lgN+log(lgN)+3.0))+3000000ULL;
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

        uint64_t *buf=(uint64_t*)aligned_alloc(64,SW*8);

        uint64_t lo0=F+(uint64_t)s0*2*SODD;

        /* nxt[i] = slot of first composite for sp[i] in segment s0 */
        std::vector<uint64_t> nxt(NP);
        for(size_t i=0;i<NP;i++){
            uint64_t st=first_odd_mult(sp[i],lo0);
            nxt[i]=(st>=lo0) ? (st-lo0)/2 : 0;
        }

        /* boundary: index where sp[boundary]² >= lo0 */
        size_t bnd=0;
        while(bnd<NP && (uint64_t)sp[bnd]*(uint64_t)sp[bnd]<lo0) bnd++;

        for(long long s=s0;s<s1;s++){
            uint64_t lo=F+(uint64_t)s*2*SODD;
            uint64_t hi=lo+2*SODD; if(hi>LIMIT+2) hi=LIMIT+2;
            uint64_t nodd=(hi-lo)/2;
            size_t nw=(nodd+63)/64;
            memset(buf,0,nw*8);

            /* Advance boundary for this segment */
            while(bnd<NP && (uint64_t)sp[bnd]*(uint64_t)sp[bnd]<lo){
                /* This prime just became "small": initialise nxt */
                uint64_t st=first_odd_mult(sp[bnd],lo);
                nxt[bnd]=(st>=lo)?(st-lo)/2:0;
                bnd++;
            }

            /* Loop A: primes with p²<lo — use nxt[], step by p each time */
            for(size_t i=0;i<bnd;i++){
                uint64_t p=sp[i];
                uint64_t slot=nxt[i];
                for(;slot<nodd;slot+=p)
                    buf[slot>>6]|=1ULL<<(slot&63);
                nxt[i]=slot-nodd;          /* carry to next segment */
            }

            /* Loop B: primes with p²>=lo — start = (p²-lo)/2 if p²<hi */
            for(size_t i=bnd;i<NP;i++){
                uint64_t p=sp[i];
                uint64_t p2=p*p;
                if(p2>=hi) break;          /* all subsequent p have p²>hi too */
                uint64_t slot=(p2-lo)/2;   /* p² is odd, lo is odd → diff even */
                for(;slot<nodd;slot+=p)
                    buf[slot>>6]|=1ULL<<(slot&63);
                /* don't update nxt[i]: loop B primes get picked up by bnd advance */
            }

            scnt[s]=popcount_inv(buf,nodd);
        }
        free(buf);
    }

    long long running=1, tgt=-1;
    for(long long s=0;s<NS;s++){
        if(running+scnt[s]>=(long long)TARGET){tgt=s;break;}
        running+=scnt[s];
    }
    if(tgt<0){fprintf(stderr,"LIMIT too small\n");return 1;}

    /* Serial re-sieve of target segment */
    uint64_t lo=F+(uint64_t)tgt*2*SODD;
    uint64_t hi=lo+2*SODD; if(hi>LIMIT+2) hi=LIMIT+2;
    uint64_t nodd=(hi-lo)/2;
    size_t nw=(nodd+63)/64;
    uint64_t *buf=(uint64_t*)aligned_alloc(64,SW*8);
    memset(buf,0,nw*8);

    for(size_t i=0;i<NP;i++){
        uint64_t p=sp[i];
        uint64_t st=first_odd_mult(p,lo);
        if(st>=hi) break;
        for(uint64_t m=st;m<hi;m+=2*p){
            uint64_t sl=(m-lo)/2; buf[sl>>6]|=1ULL<<(sl&63);
        }
    }

    long long need=(long long)TARGET-running, found=0;
    uint64_t answer=0;
    for(size_t w=0;w<nw&&found<need;w++){
        uint64_t bits=~buf[w];
        if(w==nw-1&&nodd%64) bits&=(1ULL<<(nodd%64))-1ULL;
        while(bits&&found<need){
            int b=__builtin_ctzll(bits);
            answer=lo+2ULL*((uint64_t)w*64+(uint64_t)b);
            found++; bits&=bits-1;
        }
    }
    free(buf);
    printf("The %llu-th prime is: %llu\n",(unsigned long long)TARGET,(unsigned long long)answer);
    return 0;
}