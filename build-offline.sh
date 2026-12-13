#!/bin/sh
# Build a self-contained jrnl from pre-provisioned model files and Go modules.
# Pass the output path as $1. GOOS and GOARCH select the target as usual.
set -eu
out=${1:-./jrnl}
case "$out" in /*) ;; *) out="$PWD/$out" ;; esac
cd "$(dirname "$0")"
if [ -z "${JRNL_MODEL_DIR:-}" ]; then
 case "$(uname -s)" in
  Darwin) cache="$HOME/Library/Caches" ;;
  *) cache="${XDG_CACHE_HOME:-$HOME/.cache}" ;;
 esac
 JRNL_MODEL_DIR="$cache/jrnl/models/bge-small-en-v1.5-5c38ec7"
fi

# Stage in a private directory so go:embed cannot pick up an unrelated
# model in the checkout. An ordinary build stays small.
tmp=$(mktemp -d)
cleanup() {
 rm -f "$tmp"/*.go "$tmp/go.mod" "$tmp/go.sum" "$tmp/model.sha256" "$tmp/MODEL-LICENSE" "$tmp/SQLITE-VEC-LICENSE" "$tmp/model.onnx" "$tmp/tokenizer.json"
 rmdir "$tmp"
}
trap cleanup EXIT
cp ./*.go go.mod go.sum model.sha256 MODEL-LICENSE SQLITE-VEC-LICENSE "$tmp/"
cp "$JRNL_MODEL_DIR/model.onnx" "$JRNL_MODEL_DIR/tokenizer.json" "$tmp/"
cd "$tmp"
if command -v sha256sum >/dev/null 2>&1; then
 sha256sum -c model.sha256
else
 shasum -a 256 -c model.sha256
fi
GOPROXY=off GOTOOLCHAIN=local GOWORK=off CGO_ENABLED=0 GOEXPERIMENT=simd \
 go build -tags offline -trimpath -ldflags "-s -w -X main.version=${VERSION:-dev}" -o "$out" .
