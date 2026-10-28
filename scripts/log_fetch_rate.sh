#!/usr/bin/env bash
# Log the shard fetch's throughput every 10 min for up to 12 h (ROADMAP §6.0, link-cap notes).
#
#   bash scripts/log_fetch_rate.sh [DEST] [LOG]
#
# Appends "<IST time>  bytes=<on disk>  MBps=<since last sample>" to LOG (default
# ~/data/fetch_rate.log). Read-only: no network, negligible memory. Stops by itself when
# scripts/fetch_shards.sh is no longer running.
set -u
DEST=${1:-$HOME/data/wake_vision_hf}
LOG=${2:-$HOME/data/fetch_rate.log}
bytes() { find "$DEST" -name '*.parquet' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}'; }
stamp() { TZ=Asia/Kolkata date '+%F %T %Z'; }

prev=$(bytes); prev_t=$(date +%s)
echo "# started $(stamp)  bytes=$prev" >> "$LOG"
for _ in $(seq 1 72); do
  sleep 600
  now=$(bytes); t=$(date +%s)
  rate=$(awk -v a="$prev" -v b="$now" -v dt=$((t - prev_t)) 'BEGIN { printf "%.3f", (b - a) / dt / 1e6 }')
  echo "$(stamp)  bytes=$now  MBps=$rate" >> "$LOG"
  prev=$now; prev_t=$t
  pgrep -f fetch_shards.sh > /dev/null || { echo "# fetch_shards.sh no longer running $(stamp)" >> "$LOG"; break; }
done
