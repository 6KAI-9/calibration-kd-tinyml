#!/usr/bin/env bash
# Fetch the Wake Vision parquet shards listed in manifests/hf_shards_v1.tsv (ROADMAP §6.0).
#
#   bash scripts/fetch_shards.sh [DEST]        # DEST defaults to ~/data/wake_vision_hf (ext4)
#
# Stage 1: validation + test. Stage 2: train_quality — started only if stage 1 verified
# clean. Every shard is size- and SHA-256-checked against the list; a shard already on disk
# and verified is skipped ("OK (cached)"); a partial file is resumed (curl -C -). A shard
# that fails verification is deleted and reported as FAIL. Safe to re-run at any time —
# but never run two copies at once: both would append to the same partial file.
#
# The link is capped at ~1.75-2.0 MB/s and parallel tools do not raise it (DECISIONS.md);
# this fetches one shard at a time on purpose. Test overrides: HF_BASE, SHARD_LIST.
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
LIST=${SHARD_LIST:-$REPO/manifests/hf_shards_v1.tsv}
DEST=${1:-$HOME/data/wake_vision_hf}
BASE=${HF_BASE:-https://huggingface.co/datasets/Harvard-Edge/Wake-Vision/resolve/main}

verified() {  # verified <file> <size> <sha256>
  [ -f "$1" ] && [ "$(stat -c %s "$1")" = "$2" ] && echo "$3  $1" | sha256sum -c --quiet - 2>/dev/null
}

fetch() {  # reads "path<TAB>size<TAB>sha256" lines on stdin; returns the number of failures
  local fails=0 path size sha out attempt
  while IFS=$'\t' read -r path size sha; do
    [ -n "$path" ] || continue
    out="$DEST/$path"
    mkdir -p "$(dirname "$out")"
    if verified "$out" "$size" "$sha"; then echo "OK (cached) $path"; continue; fi
    for attempt in 1 2 3 4 5 6 7 8; do
      curl -sSL --fail --retry 5 --retry-all-errors --connect-timeout 30 \
           --speed-limit 1000 --speed-time 120 -C - -o "$out" "$BASE/$path" < /dev/null
      [ -f "$out" ] && [ "$(stat -c %s "$out")" -ge "$size" ] && break
      sleep 5
    done
    if verified "$out" "$size" "$sha"; then
      echo "OK $path"
    else
      echo "FAIL $path"; rm -f "$out"; fails=$((fails + 1))
    fi
  done
  return "$fails"
}

echo "=== stage 1: validation + test -> $DEST ($(date '+%F %T'))"
if ! grep -E $'^data/(validation|test)-' "$LIST" | fetch; then
  echo "validation/test did not verify clean — train_quality NOT started"
  exit 1
fi
echo "=== stage 2: train_quality ($(date '+%F %T'))"
grep $'^data/train_quality' "$LIST" | fetch
code=$?
echo "=== finished $(date '+%F %T') failures=$code"
exit "$code"
