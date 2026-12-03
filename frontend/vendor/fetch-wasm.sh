#!/bin/sh
# Downloads the two wasm runtimes into vendor/ so the demo needs no CDN at runtime.
# Run from anywhere: sh frontend/vendor/fetch-wasm.sh   (use this in the Docker build)
set -eu
cd "$(dirname "$0")"
get() { # url, destination, sha256
  [ -f "$2" ] || curl -fsSL -o "$2" "$1"
  echo "$3  $2" | shasum -a 256 -c -
}
get https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm/vision_wasm_internal.wasm mediapipe/vision_wasm_internal.wasm 225bc06c0f51a9cf31fea0e9e0b0243e9e01fb5ef332cc1a7fa6656dbdfdaabf
get https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.wasm ort/ort-wasm-simd-threaded.wasm 4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d
