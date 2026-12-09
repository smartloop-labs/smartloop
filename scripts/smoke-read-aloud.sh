#!/usr/bin/env bash
# Read a sentence aloud with the slp-speech and Kokoro files bundled in a
# dist directory, and check a WAV of plausible length comes out.
#
#   scripts/smoke-read-aloud.sh dist/slp
set -euo pipefail

dist="${1:?usage: smoke-read-aloud.sh <dist dir>}"
program="$dist/slp-speech"
[ -f "$program.exe" ] && program="$program.exe"
models="$dist/speech"
out="$(mktemp -d)/hello.wav"

"$program" \
  --voice "$models/kokoro-q8f16.onnx" \
  --dict "$models/kokoro-us_gold.json" \
  --dict "$models/kokoro-us_silver.json" \
  --say "Hello. This build reads replies aloud." \
  --style "$models/kokoro-voices-af_heart.bin" \
  --out "$out"

# Two sentences at 24 kHz, 16-bit: well over a second, well under ten.
bytes="$(wc -c < "$out" | tr -d ' ')"
if [ "$bytes" -lt 48000 ] || [ "$bytes" -gt 480000 ]; then
  echo "FAIL: read-aloud WAV is $bytes bytes"
  exit 1
fi
echo "OK: slp-speech read aloud ($bytes bytes)"
