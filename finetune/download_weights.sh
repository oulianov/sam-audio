#!/bin/bash
# Downloads the weights for local evaluation and fine-tuning into finetune/outputs/weights/,
# with curl: resumable, and with DNS over HTTPS so it works when the system resolver does not.
# Needs a Hugging Face token with access to the gated SAM Audio repository: HF_TOKEN in
# the environment, or the file written by `hf auth login`. It is sent to huggingface.co only.
set -uo pipefail
cd "$(dirname "$0")/outputs" 2>/dev/null || { mkdir -p "$(dirname "$0")/outputs" && cd "$(dirname "$0")/outputs"; }
SAM_AUDIO=${1:-facebook/sam-audio-small}
TOKEN=${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token")}

fetch() {  # repo, file
  local out="weights/$(basename "$1")/$2"
  mkdir -p "$(dirname "$out")"
  [ -e "$out.done" ] && return 0
  until curl --fail --location --silent --show-error --continue-at - \
      --doh-url https://1.1.1.1/dns-query \
      --header @<(printf 'Authorization: Bearer %s' "$TOKEN") \
      --output "$out" "https://huggingface.co/$1/resolve/main/$2"; do
    echo "retrying $1/$2 in 10 s"; sleep 10
  done
  touch "$out.done"; echo "$out $(du -h "$out" | cut -f1)"
}

fetch "$SAM_AUDIO" config.json
fetch "$SAM_AUDIO" checkpoint.pt
# T5 also ships TensorFlow, Flax and Rust copies of its weights; only these are used.
for name in config.json model.safetensors spiece.model tokenizer.json; do fetch google-t5/t5-base "$name"; done
