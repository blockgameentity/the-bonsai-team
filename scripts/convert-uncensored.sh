#!/usr/bin/env bash
# Build a NInfer artifact of kelsey1337's Ternary Bonsai 2.5 27B Uncensored (AtomicChat's abliteration,
# PrismML's MTP head) in the PQ2_0 packing, the same way upstream built the stock
# WaveCut/Ternary-Bonsai-2.5-27B-PQ2_0-NInfer-v3 (docs/weight-conversion.md), Vision included, with
# templates/qwen3_8-caveman.jinja as the chat template baked into the artifact (caveman voice in
# answers and in <think>; a request turns it off with chat_template_kwargs {"caveman": false}).
# Every input is pinned and sha256-checked. Text tower and MTP head are stored without rounding.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
src=models/src
mkdir -p "$src/Qwen3.8-27B"

get() { # url out [sha256]
  local url=$1 out=$2 sha=${3:-}
  if [ -n "$sha" ] && [ -f "$out" ] && echo "$sha  $out" | sha256sum -c --quiet - 2>/dev/null; then
    echo "present: $out"; return 0
  fi
  echo "downloading $out"
  curl -L --fail -C - -o "$out.part" "$url"
  if [ -n "$sha" ]; then echo "$sha  $out.part" | sha256sum -c --quiet - || { echo "sha256 mismatch: $out.part" >&2; exit 1; }; fi
  mv -f "$out.part" "$out"
}

# The uncensored PQ2_0 GGUF with PrismML's MTP head (block 64).
gguf_rev=ad67f3e0770aefcdac514848ee3595d7edcdf7ad
gguf=Ternary-Bonsai-2.5-27B-Uncensored-PQ2_0-mtp.gguf
get "https://huggingface.co/kelsey1337/Ternary-Bonsai-2.5-27B-Uncensored-MTP-GGUF/resolve/$gguf_rev/$gguf" \
  "$src/$gguf" d2761cd8929758d25793c27d5221e4f10e11952a0683db535272013f66e539e1

# --model needs only Qwen3.8-27B's config and tokenizer files, not its weights.
qwen_rev=37561816e66b5b9153b1b64c10968c18c1e6f4a0
for f in config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja; do
  [ -f "$src/Qwen3.8-27B/$f" ] || get "https://huggingface.co/Qwen/Qwen3.8-27B/resolve/$qwen_rev/$f" "$src/Qwen3.8-27B/$f"
done

# The release's vision tower (Qwen3.8-27B's), from PrismML's stock GGUF repo; the published stock
# artifact uses the same BF16 mmproj.
mm_rev=28a7093cc25bc151cc2b284c5570f12ce343fdcf
mmproj=Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf
get "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/$mm_rev/$mmproj" \
  "$src/$mmproj" e287342d92332fa3577ed1d42e921dac9370c08da58ba9337fa450f6cc76cfd7
for f in preprocessor_config.json video_preprocessor_config.json; do
  [ -f "$src/Qwen3.8-27B/$f" ] || get "https://huggingface.co/Qwen/Qwen3.8-27B/resolve/$qwen_rev/$f" "$src/Qwen3.8-27B/$f"
done

[ "${1:-}" = --download-only ] && { echo "downloads done"; exit 0; }

out=models/Ternary-Bonsai-2.5-27B-Uncensored-Caveman-Vision-PQ2_0-ninfer-v3.ninfer
# The converter refuses to overwrite; a rebuild (e.g. after a template change) replaces the old output.
rm -f -- "$out" "$out.conversion.json"
nix build ./nix#ninfer-convert --no-link
conv=$(nix path-info ./nix#ninfer-convert)/bin/ninfer-convert
"$conv" \
  --model "$root/$src/Qwen3.8-27B" \
  --recipe bonsai2_27b_ternary \
  --source ternary="$root/$src/$gguf" \
  --source vision="$root/$src/$mmproj" \
  --components text,vision,mtp \
  --resource chat_template.jinja="$root/templates/qwen3_8-caveman.jinja" \
  --proposal \
  --device cpu \
  --name bonsai2.5-27b-uncensored-caveman \
  --out "$root/$out"
ls -l "$out"
echo "done: $out  (the GGUF in $src can be deleted now)"
