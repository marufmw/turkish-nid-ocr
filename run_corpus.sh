#!/usr/bin/env bash
# Runs mrzcheck against every image in testdata/corpus (or the directory
# given as $1), one at a time via -image (so no front/back pairing logic
# is needed — every image is processed independently regardless of
# filename). Builds the binary first if it doesn't exist yet.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CORPUS_DIR="${1:-$SCRIPT_DIR/testdata/corpus}"
BINARY="${MRZCHECK_BIN:-$SCRIPT_DIR/mrzcheck}"

export PATH="$HOME/.local/bin:$HOME/go-sdk/bin:$PATH"

if [ ! -x "$BINARY" ]; then
  echo "Building mrzcheck..." >&2
  (cd "$SCRIPT_DIR" && go build -o "$BINARY" .)
fi

if [ ! -d "$CORPUS_DIR" ]; then
  echo "corpus directory not found: $CORPUS_DIR" >&2
  exit 1
fi

shopt -s nullglob nocaseglob
images=("$CORPUS_DIR"/*.png "$CORPUS_DIR"/*.jpg "$CORPUS_DIR"/*.jpeg "$CORPUS_DIR"/*.webp)
shopt -u nullglob nocaseglob

if [ ${#images[@]} -eq 0 ]; then
  echo "no images found in $CORPUS_DIR" >&2
  exit 1
fi

fail_count=0
for img in "${images[@]}"; do
  echo "############################################"
  echo "# $(basename "$img")"
  echo "############################################"
  if ! "$BINARY" -image "$img" -unsafe-print-pii; then
    echo "  [FAILED: $img]" >&2
    fail_count=$((fail_count + 1))
  fi
  echo
done

echo "Processed ${#images[@]} image(s), ${fail_count} failure(s)."
if [ "$fail_count" -gt 0 ]; then
  exit 1
fi
