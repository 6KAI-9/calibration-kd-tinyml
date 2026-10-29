#!/usr/bin/env bash
# Fetch the Wake Vision parquet shards listed in manifests/hf_shards_v1.tsv (ROADMAP §6.0).
#
#   bash scripts/fetch_shards.sh [DEST]        # DEST defaults to ~/data/wake_vision_hf (ext4)
#
# Stage 1: validation + test. Stage 2: train_quality — started only if stage 1 verified
# clean. Every shard is size- and SHA-256-checked against the list; a shard already on disk
# and verified is skipped ("OK (cached)"); a partial file is resumed (curl -C -). Safe to
# re-run at any time — but never run two copies at once: both would append to one partial.
#
# Built for a link that drops often. The failure mode guarded against is a silent stall:
# curl aborts a transfer slower than 1 KB/s for 60 s (a half-open connection) and the
# attempt is retried, resuming from the partial. Verdicts per shard:
#   OK          size and SHA-256 match
#   INCOMPLETE  attempts exhausted while short — the partial is KEPT for the next resume
#   BAD         checksum mismatch, or larger than expected (a full body appended to a
#               partial) — the file is DELETED; after 3 BAD verdicts the shard is GAVE UP
# Each stage makes FETCH_PASSES passes; later passes revisit only the failures. A round that
# ends with retryable failures is re-run after FETCH_ROUND_DELAY s, up to FETCH_ROUNDS
# rounds; shards verified earlier in this run are not re-hashed. Every outcome is
# timestamped. The link is capped at ~1.75-2.0 MB/s and parallel tools do not raise it
# (DECISIONS.md), so this fetches one shard at a time on purpose.
#
# Knobs (defaults): FETCH_RETRIES=5 FETCH_RETRY_DELAY=10 FETCH_PASSES=3 FETCH_ROUNDS=30
# FETCH_ROUND_DELAY=300. Test overrides: HF_BASE, SHARD_LIST.
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
LIST=${SHARD_LIST:-$REPO/manifests/hf_shards_v1.tsv}
DEST=${1:-$HOME/data/wake_vision_hf}
BASE=${HF_BASE:-https://huggingface.co/datasets/Harvard-Edge/Wake-Vision/resolve/main}
RETRIES=${FETCH_RETRIES:-5}
RETRY_DELAY=${FETCH_RETRY_DELAY:-10}
PASSES=${FETCH_PASSES:-3}
ROUNDS=${FETCH_ROUNDS:-30}
ROUND_DELAY=${FETCH_ROUND_DELAY:-300}
MAX_BAD=3

declare -A STATUS=() BAD=()  # STATUS: ok | incomplete | bad | gaveup; BAD: verdict count

log() { echo "$(date '+%F %T %z') $*"; }

size_of() { if [ -f "$1" ]; then stat -c %s "$1"; else echo 0; fi; }

sha_ok() { echo "$2  $1" | sha256sum -c --quiet - >/dev/null 2>&1; }

mark_bad() {  # mark_bad <path> <out> <reason>
  rm -f "$2"
  BAD[$1]=$(( ${BAD[$1]:-0} + 1 ))
  log "BAD $1 ($3) [${BAD[$1]}/$MAX_BAD]"
  if [ "${BAD[$1]}" -ge "$MAX_BAD" ]; then
    STATUS[$1]=gaveup; log "GAVE UP $1"
  else
    STATUS[$1]=bad
  fi
}

fetch_one() {  # fetch_one <path> <size> <sha256>; returns 0 only on OK
  local path=$1 size=$2 sha=$3 out=$DEST/$1 have attempt
  mkdir -p "$(dirname "$out")"
  have=$(size_of "$out")
  if [ "$have" -gt "$size" ]; then
    mark_bad "$path" "$out" "oversized: $have > $size bytes"
    [ "${STATUS[$path]}" = gaveup ] && return 1
  elif [ "$have" -eq "$size" ] && [ "${STATUS[$path]:-}" != bad ]; then
    if sha_ok "$out" "$sha"; then STATUS[$path]=ok; log "OK (cached) $path"; return 0; fi
  fi
  for ((attempt = 0; attempt <= RETRIES; attempt++)); do
    [ "$attempt" -gt 0 ] && sleep "$RETRY_DELAY"
    curl -sSL --fail --connect-timeout 30 --keepalive-time 30 \
         --speed-limit 1000 --speed-time 60 -C - -o "$out" "$BASE/$path" < /dev/null
    have=$(size_of "$out")
    if [ "$have" -gt "$size" ]; then
      mark_bad "$path" "$out" "oversized: $have > $size bytes"
      [ "${STATUS[$path]}" = gaveup ] && return 1
    elif [ "$have" -eq "$size" ]; then
      break
    fi
  done
  if [ "$have" -lt "$size" ]; then
    STATUS[$path]=incomplete; log "INCOMPLETE $path ($have of $size bytes, partial kept)"
    return 1
  fi
  if sha_ok "$out" "$sha"; then STATUS[$path]=ok; log "OK $path"; return 0; fi
  mark_bad "$path" "$out" "checksum mismatch"
  return 1
}

run_stage() {  # run_stage <regex>; returns 0 if every shard in the stage is OK
  local line path size sha pass todo next
  mapfile -t todo < <(grep -E "$1" "$LIST")
  for ((pass = 1; pass <= PASSES && ${#todo[@]} > 0; pass++)); do
    [ "$pass" -gt 1 ] && log "--- pass $pass/$PASSES: ${#todo[@]} shard(s) left"
    next=()
    for line in "${todo[@]}"; do
      IFS=$'\t' read -r path size sha <<< "$line"
      [ -n "$path" ] || continue
      case ${STATUS[$path]:-} in ok | gaveup) continue ;; esac
      fetch_one "$path" "$size" "$sha" || { [ "${STATUS[$path]}" = gaveup ] || next+=("$line"); }
    done
    todo=("${next[@]}")
  done
  for line in $(grep -E "$1" "$LIST" | cut -f1); do
    [ "${STATUS[$line]:-}" = ok ] || return 1
  done
}

summarise() {  # summarise <round>; returns 0 if any failure is still retryable
  local path retryable=1 n=0
  for path in "${!STATUS[@]}"; do [ "${STATUS[$path]}" = ok ] || n=$((n + 1)); done
  log "=== $n shard(s) did not verify after round $1:"
  for path in $(printf '%s\n' "${!STATUS[@]}" | sort); do
    case ${STATUS[$path]} in
      ok) ;;
      gaveup) echo "FAIL $path (gave up after $MAX_BAD bad verdicts)" ;;
      incomplete) echo "FAIL $path (incomplete: $(size_of "$DEST/$path") bytes on disk)"
                  retryable=0 ;;
      *) echo "FAIL $path (${STATUS[$path]})"; retryable=0 ;;
    esac
  done
  return "$retryable"
}

for ((round = 1; round <= ROUNDS; round++)); do
  log "=== round $round/$ROUNDS -> $DEST"
  log "=== stage 1: validation + test"
  if run_stage $'^data/(validation|test)-'; then
    log "=== stage 2: train_quality"
    if run_stage $'^data/train_quality'; then log "=== finished: every shard verified"; exit 0; fi
  else
    log "validation/test did not verify clean — train_quality NOT started"
  fi
  summarise "$round" || { log "=== nothing left to retry"; exit 1; }
  if [ "$round" -lt "$ROUNDS" ]; then
    log "=== next round in ${ROUND_DELAY}s"; sleep "$ROUND_DELAY"
  fi
done
log "=== gave up after $ROUNDS rounds"
exit 1
