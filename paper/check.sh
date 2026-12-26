#!/usr/bin/env bash
# Build with intermediates and report the page on which the main text ends (must be <= 9) and LaTeX warnings.
cd "$(dirname "$0")"; mkdir -p build
TECTONIC_CACHE_DIR=/var/tmp/cfrisk/texcache /var/tmp/cfrisk/texenv/bin/tectonic -X compile --keep-logs --keep-intermediates --outdir build main.tex > build/tectonic.out 2>&1 || { tail -20 build/tectonic.out; exit 1; }
cp build/main.pdf main.pdf
echo "endmain page: $(grep -o 'endmain}{{[^}]*}{[0-9]*' build/main.aux | sed 's/.*{//')"
grep -E "undefined|Overfull" build/main.log | sort | uniq -c | head
