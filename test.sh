#!/bin/bash
# Check known n-th primes (OEIS A006988 / A000040). Usage: ./test.sh [extra prime args, e.g. --scalar]
set -u
BIN=${BIN:-./prime}
FAST=${FAST:-0}   # FAST=1 skips n >= 1e8
cases="1:2 2:3 3:5 4:7 5:11 6:13 7:17 10:29 100:541 1000:7919 10000:104729 100000:1299709
1000000:15485863 10000000:179424673 100000000:2038074743 1000000000:22801763489"
fail=0
for c in $cases; do
  n=${c%%:*}; want=${c##*:}
  if [ "$FAST" = 1 ] && [ "$n" -ge 100000000 ]; then continue; fi
  got=$($BIN "$n" "$@" | awk '/^prime/ {print $3}')
  if [ "$got" = "$want" ]; then echo "ok   n=$n -> $got"
  else echo "FAIL n=$n: got '$got', want $want"; fail=1; fi
done
# thread-count independence
for t in 1 3 7; do
  got=$($BIN 10000000 -t $t "$@" | awk '/^prime/ {print $3}')
  [ "$got" = 179424673 ] && echo "ok   n=1e7 with -t $t" || { echo "FAIL n=1e7 -t $t: $got"; fail=1; }
done
[ $fail = 0 ] && echo "all tests passed" || echo "TESTS FAILED"
exit $fail
