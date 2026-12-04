# billionth-prime-sieve

Find the n-th prime (default n = 1,000,000,000 -> **22,801,763,489**) in about one second with a
segmented sieve of Eratosthenes, AVX-512 and OpenMP. One C++ file, about 220 lines.

```
$ ./prime
n        : 1000000000
prime    : 22801763489
time     : 1.016 s
threads  : 24 (AVX-512)
sieved   : 3..22804286108
```

## Build, run, test

```
make                 # g++ -O3 -march=native -fopenmp (CXX=clang++ also works if libomp is installed)
./prime [n] [-t threads] [--scalar]   # n accepts 1e9, 2.5e8, 1000 ...; default 1e9, all hardware threads
make test            # n = 1..10^9 against known values, plus thread-count checks
make bench           # median of 5 runs at n = 1e9
```

`make ARCH=-march=x86-64-v2` builds for a baseline CPU. AVX-512 is chosen at runtime
(`__builtin_cpu_supports`); on CPUs without it the scalar counting loop is used, so the binary never
dies with SIGILL. `--scalar` forces that path.

## How it works

1. **Bound.** The n-th prime is below `n(ln n + ln ln n - 1 + (ln ln n - 2)/ln n)` for n >= 688,383
   (Dusart), and below `n(ln n + ln ln n)` for n >= 6. That gives the sieve limit (about 22.80e9 for
   n = 1e9, only 0.01% above the answer). If the bound were ever too small the limit doubles and it retries.
2. **Odd-only byte sieve.** Even numbers are skipped; one byte per odd number. The range is cut into
   segments of 262,144 bytes (512K integers) that fit in L2, so marking composites stays in cache.
   Writing a byte avoids the read-modify-write of a bit sieve.
3. **Segmented marking.** Only primes up to sqrt(limit) (about 14k odd primes) are needed. Each thread
   owns a contiguous run of segments and keeps, for every small prime, the offset of its next
   multiple, so moving to the next segment costs nothing extra.
4. **AVX-512 counting.** After marking, zero bytes are primes: `vpcmpeqb` against zero gives a 64-bit
   mask per 64 bytes and `popcnt` adds it up.
5. **Locate.** Per-segment counts are summed (2 counts as prime #1) to find the segment holding the
   n-th prime; that single segment is sieved again and scanned for the exact value.

The scalar path is nearly as fast here (1.09 s vs 1.02 s) because the time goes into the marking loops
and memory traffic, not the counting.

## Benchmark

Machine: AMD Ryzen AI 9 HX 370 (Zen 5, 12 cores / 24 threads), Ubuntu, g++ 15.2.0, `-O3 -march=native -funroll-loops -fopenmp`.

| n | threads | time | notes |
|---|---|---|---|
| 1e9 -> 22,801,763,489 | 24 | 1.02 s | median of 5 (min 1.01, max 1.05), AVX-512 |
| 1e9 | 24 | about 1.09 s | `--scalar`, median of 5 |
| 1e9 | 12 | 1.24 s | median of 5 |
| 1e10 -> 252,097,800,623 | 24 | 13.7 s | single run |

Timings vary with thermals and power mode.

## The full engine

This repo is the small, readable version. For a hand-written assembly engine that gets p(1e9) in
tens of milliseconds, plus Meissel-Lehmer and Gourdon work up to 10^16, see
[quest-to-find-1billion-primes-under-a-sec](https://github.com/rishindra2005/quest-to-find-1billion-primes-under-a-sec).

## License

MIT, see [LICENSE](LICENSE).
