#!/usr/bin/env bash
# Fetch the two artifacts at pinned Hugging Face revisions and check them against the SHA256SUMS
# published next to them. Resumable: a re-run continues a partial download of the same revision.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models

fetch() { # repo revision file sha256 size
  local repo=$1 rev=$2 file=$3 sha=$4 size=$5
  local out="models/$file" part="models/$file.$rev.part"
  if [ -f "$out" ] && [ "$(stat -c %s "$out")" = "$size" ]; then
    echo "present: $out (checking sha256...)"
    echo "$sha  $out" | sha256sum -c --quiet - && return 0
    echo "checksum mismatch, re-downloading $out" >&2; rm -f -- "$out"
  fi
  echo "downloading $repo@${rev:0:10} $file ($((size / 1048576)) MiB)"
  curl -L --fail -C - -o "$part" "https://huggingface.co/$repo/resolve/$rev/$file"
  [ "$(stat -c %s "$part")" = "$size" ] || { echo "size mismatch on $part" >&2; exit 1; }
  echo "$sha  $part" | sha256sum -c --quiet - || { echo "sha256 mismatch on $part; delete it and retry" >&2; exit 1; }
  mv -f -- "$part" "$out"
  echo "ok: $out"
}

fetch WaveCut/Ternary-Bonsai-2.5-27B-PQ2_0-NInfer-v3 0bffd078331c007017e224f82ab002193f88440a \
  Ternary-Bonsai-2.5-27B-PQ2_0-ninfer-v3.ninfer \
  476ed21eb4c0a99fee491eff111257d00514188c3e304a7b1fef7fd5941dc6b7 7916473344

fetch WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-v3 7c1ef96fd09983f45c94b9bf5a2a19af88c77403 \
  Qwen3.8-27B-DSpine-b16-ninfer-v3.ninfer \
  7bba5df74fc26f5171f49da8248509ea42a1f5b1caa9d16deed6ccc1a7101fbb 2434027008
