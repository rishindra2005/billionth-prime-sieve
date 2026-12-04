/*
 * prime.cpp - find the n-th prime with a segmented odd-only byte sieve.
 *
 *   ./prime [n] [-t threads] [--scalar]
 *
 * Each thread sieves its own contiguous run of 256 KB segments (one byte per
 * odd number, so a segment stays in L2). Segments are counted with AVX-512
 * when the CPU has it (runtime check), otherwise with a scalar loop. Per-segment
 * prime counts locate the segment holding the n-th prime, which is then
 * re-sieved to pick out the exact value.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <omp.h>
#if defined(__x86_64__)
#include <immintrin.h>
#define HAVE_X86 1
#endif

typedef uint64_t u64;
typedef uint32_t u32;

static const u32 SEG = 1u << 18;   /* odd numbers per segment (= bytes), covers 512K integers */
static const u64 FIRST = 3;        /* sieve starts at 3, 2 is handled separately */

/* ---- counting zero bytes (= primes) in a sieved segment ---- */

static u64 count_zeros_scalar(const uint8_t *d, u32 n)
{
    u64 c = 0;
    for (u32 i = 0; i < n; i++) c += (d[i] == 0);
    return c;
}

#ifdef HAVE_X86
__attribute__((target("avx512f,avx512bw")))
static u64 count_zeros_avx512(const uint8_t *d, u32 n)
{
    u64 c = 0;
    u32 i = 0;
    const __m512i z = _mm512_setzero_si512();
    for (; i + 64 <= n; i += 64) {
        __m512i v = _mm512_loadu_si512((const void *)(d + i));
        c += __builtin_popcountll(_mm512_cmpeq_epi8_mask(v, z));
    }
    for (; i < n; i++) c += (d[i] == 0);
    return c;
}
#endif

typedef u64 (*count_fn)(const uint8_t *, u32);

/* ---- helpers ---- */

/* Odd primes <= lim (plain sieve, lim is ~150k for n = 1e9). */
static std::vector<u32> small_primes(u64 lim)
{
    std::vector<uint8_t> c(lim + 1, 0);
    for (u64 i = 3; i * i <= lim; i += 2)
        if (!c[i]) for (u64 j = i * i; j <= lim; j += 2 * i) c[j] = 1;
    std::vector<u32> v;
    for (u64 i = 3; i <= lim; i += 2) if (!c[i]) v.push_back((u32)i);
    return v;
}

/* First odd multiple of p that is >= lo and >= p*p. */
static inline u64 first_odd_mult(u64 p, u64 lo)
{
    u64 base = lo > p * p ? lo : p * p;
    u64 r = base % p;
    u64 st = r ? base + (p - r) : base;
    if (!(st & 1)) st += p;
    return st;
}

/* Upper bound for the n-th prime (Dusart 1999 / 2010), n >= 2. */
static u64 prime_upper_bound(u64 n)
{
    if (n < 6) return 15;
    double x = (double)n, l = log(x), ll = log(l);
    double b = (n >= 688383) ? x * (l + ll - 1.0 + (ll - 2.0) / l)
                             : x * (l + ll);
    return (u64)b + 1;
}

/* Sieve one segment from scratch: all odd primes with p*p < hi. */
static void sieve_segment(uint8_t *buf, u64 lo, u64 hi, const std::vector<u32> &sp)
{
    u32 nodd = (u32)((hi - lo) / 2);
    memset(buf, 0, SEG);
    for (u32 p : sp) {
        u64 st = first_odd_mult(p, lo);
        if (st >= hi) { if ((u64)p * p >= hi) break; continue; }
        for (u32 s = (u32)((st - lo) / 2); s < nodd; s += p) buf[s] = 1;
    }
}

/* Returns the n-th prime, or 0 if `limit` was too small. */
static u64 nth_prime(u64 n, u64 limit, int nthreads, count_fn count)
{
    u64 sqrtL = (u64)sqrt((double)limit) + 2;
    std::vector<u32> sp = small_primes(sqrtL);
    size_t NP = sp.size();

    long long NS = (long long)((limit - FIRST) / (2 * (u64)SEG) + 1);
    std::vector<u64> scnt(NS, 0);

#pragma omp parallel num_threads(nthreads)
    {
        int tid = omp_get_thread_num(), nthr = omp_get_num_threads();
        long long s0 = tid * NS / nthr, s1 = (tid + 1) * NS / nthr;
        uint8_t *buf = (uint8_t *)aligned_alloc(64, SEG);
        u64 lo0 = FIRST + (u64)s0 * 2 * SEG;

        /* nxt[i] = slot of the next multiple of sp[i] in the current segment. */
        std::vector<u32> nxt(NP);
        for (size_t i = 0; i < NP; i++) {
            u64 st = first_odd_mult(sp[i], lo0);
            nxt[i] = (u32)((st - lo0) / 2);
        }
        size_t bnd = 0; /* primes [0,bnd) have p*p < lo and are tracked incrementally */
        while (bnd < NP && (u64)sp[bnd] * sp[bnd] < lo0) bnd++;

        for (long long s = s0; s < s1; s++) {
            u64 lo = FIRST + (u64)s * 2 * SEG;
            u64 hi = lo + 2 * (u64)SEG; if (hi > limit + 2) hi = limit + 2;
            u32 nodd = (u32)((hi - lo) / 2);
            memset(buf, 0, SEG);

            while (bnd < NP && (u64)sp[bnd] * sp[bnd] < lo) {
                nxt[bnd] = (u32)((first_odd_mult(sp[bnd], lo) - lo) / 2);
                bnd++;
            }
            for (size_t i = 0; i < bnd; i++) {      /* p*p below the segment: stride whole segment */
                u32 p = sp[i], slot = nxt[i];
                for (; slot < nodd; slot += p) buf[slot] = 1;
                nxt[i] = slot - nodd;
            }
            for (size_t i = bnd; i < NP; i++) {     /* p*p inside the segment: start at p*p */
                u64 p2 = (u64)sp[i] * sp[i];
                if (p2 >= hi) break;
                u32 p = sp[i];
                for (u32 slot = (u32)((p2 - lo) / 2); slot < nodd; slot += p) buf[slot] = 1;
            }
            scnt[s] = count(buf, nodd);
        }
        free(buf);
    }

    /* find the segment that contains the n-th prime (2 is prime #1) */
    u64 running = 1;
    long long tgt = -1;
    for (long long s = 0; s < NS; s++) {
        if (running + scnt[s] >= n) { tgt = s; break; }
        running += scnt[s];
    }
    if (tgt < 0) return 0;

    u64 lo = FIRST + (u64)tgt * 2 * SEG;
    u64 hi = lo + 2 * (u64)SEG; if (hi > limit + 2) hi = limit + 2;
    uint8_t *buf = (uint8_t *)aligned_alloc(64, SEG);
    sieve_segment(buf, lo, hi, sp);
    u64 need = n - running, found = 0, ans = 0;
    for (u32 w = 0, nodd = (u32)((hi - lo) / 2); w < nodd; w++)
        if (!buf[w] && ++found == need) { ans = lo + 2ULL * w; break; }
    free(buf);
    return ans;
}

static bool parse_count(const char *s, u64 *out)   /* accepts 1000, 1e9, 2.5e8 */
{
    char *e; double d = strtod(s, &e);
    if (e == s || *e || !(d >= 1) || d > 1e12) return false;
    *out = (u64)(d + 0.5);
    return true;
}

int main(int argc, char **argv)
{
    u64 n = 1000000000ULL;
    int threads = omp_get_num_procs();
    bool force_scalar = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--scalar") force_scalar = true;
        else if (a == "-t" && i + 1 < argc) threads = atoi(argv[++i]);
        else if (a == "-h" || a == "--help") {
            printf("usage: %s [n] [-t threads] [--scalar]\n"
                   "  n          which prime to find (default 1e9, max 1e12)\n"
                   "  -t N       threads (default: all hardware threads)\n"
                   "  --scalar   skip AVX-512 even if available\n", argv[0]);
            return 0;
        }
        else if (!parse_count(argv[i], &n)) { fprintf(stderr, "bad argument: %s\n", argv[i]); return 2; }
    }
    if (threads < 1) { fprintf(stderr, "threads must be >= 1\n"); return 2; }

    count_fn count = count_zeros_scalar;
    const char *isa = "scalar";
#ifdef HAVE_X86
    __builtin_cpu_init();
    if (!force_scalar && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) {
        count = count_zeros_avx512; isa = "AVX-512";
    }
#endif

    double t0 = omp_get_wtime();
    u64 ans = 0, limit = 0;
    if (n == 1) { ans = 2; limit = 2; }
    else {
        limit = prime_upper_bound(n);
        while (!(ans = nth_prime(n, limit, threads, count))) limit *= 2;  /* bound is proven; safety net */
    }
    double dt = omp_get_wtime() - t0;

    printf("n        : %llu\n", (unsigned long long)n);
    printf("prime    : %llu\n", (unsigned long long)ans);
    printf("time     : %.3f s\n", dt);
    printf("threads  : %d (%s)\n", threads, isa);
    printf("sieved   : 3..%llu\n", (unsigned long long)limit);
    return 0;
}
