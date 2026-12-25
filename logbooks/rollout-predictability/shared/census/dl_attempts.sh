#!/usr/bin/env bash
# Fetch every rollout_attempts shard of the public loop-judge rollout dataset at its pinned commit.
# Usage: bash dl_attempts.sh DEST LIST   (LIST: dl_attempts.txt, one "size path" line per shard)
set -u
DEST=$1
LIST=$2
B=https://huggingface.co/datasets/open-athena/mochi-rl-105-loop-judge-rollouts-redacted/resolve/2a7d690c8284d96e26424026a074e5279154951b
mkdir -p "$DEST"
while read -r size f; do
  o="$DEST/$(echo "$f" | tr '/' '@')"
  if [ -f "$o" ] && [ "$(stat -c %s "$o")" = "$size" ]; then continue; fi
  for try in 1 2 3 4; do
    curl -sL --fail --retry 2 "$B/$f" -o "$o" && [ "$(stat -c %s "$o")" = "$size" ] && break
    sleep $((try * 20))
  done
  sleep 1
done < "$LIST"
echo DONE; ls "$DEST" | wc -l; du -sh "$DEST"
