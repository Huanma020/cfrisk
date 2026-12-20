#!/usr/bin/env bash
# Compile with tectonic (conda env /var/tmp/cfrisk/texenv, approved by huan 2026-12-20); PDF copied to paper/main.pdf.
cd "$(dirname "$0")"; mkdir -p build
TECTONIC_CACHE_DIR=/var/tmp/cfrisk/texcache /var/tmp/cfrisk/texenv/bin/tectonic -X compile --keep-logs --outdir build main.tex && cp build/main.pdf main.pdf
