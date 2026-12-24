#!/bin/bash
# Runs ruxi under a 21 GB memory cap, without swap, and reports the lowest MemAvailable seen.
# Usage: [T=seconds] tools/capped.sh bench|verify DIR|serve [options]
low=$(mktemp) || exit 1
( m=999999999; while sleep 0.3; do a=$(awk '/^MemAvailable/{print $2}' /proc/meminfo); ((a < m)) && { m=$a; echo $((m / 1024)) > "$low"; }; done ) & w=$!
trap 'kill $w; rm -f "$low"' EXIT
systemd-run --user --scope -q -p MemoryMax=21G -p MemorySwapMax=0 timeout "${T:-90}" "$(dirname "$0")/../target/release/ruxi" "$@"
r=$?
echo "exit $r | lowest MemAvailable: $(cat "$low") MiB"
exit $r
