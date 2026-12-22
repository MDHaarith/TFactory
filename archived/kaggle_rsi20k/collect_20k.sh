#!/usr/bin/env bash
set -eu
job="mdhaarith/tfactory-q8-rsi-20000-intelligence"
out="build/kaggle-rsi20k-out"
mkdir -p "$out"
for attempt in $(seq 1 180); do
  if state=$(kaggle kernels status "$job" 2>&1); then
    line="${state##*$'\n'}"
    echo "$(date) $line"
    case "$state" in
      *COMPLETE*)
        kaggle kernels output "$job" -p "$out" -o
        echo "DOWNLOADED_20K"
        exit 0
        ;;
      *ERROR*|*CANCEL*)
        kaggle kernels output "$job" -p "$out" -o || true
        exit 1
        ;;
    esac
  fi
  sleep 30
done
exit 1
