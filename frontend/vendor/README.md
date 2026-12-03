# Vendored browser runtimes

Unmodified files, pinned to exact versions. JavaScript and the detector model are committed; the two large
`.wasm` binaries (about 14 MB each, 29 MB together, over the 15 MB limit set for the repo) are git-ignored.

At runtime `js/config.js` loads each `.wasm` from this folder if present, otherwise from the pinned jsDelivr URL.
Both paths are fetched with Subresource Integrity, so bytes that do not match the SHA-256 below are rejected.
Run `sh vendor/fetch-wasm.sh` (for example in the Docker build) to make the demo independent of the CDN.

| File | Package / version | Source | Licence | SHA-256 |
| --- | --- | --- | --- | --- |
| `mediapipe/vision_bundle.mjs` | @mediapipe/tasks-vision 1.2.3 | https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/vision_bundle.mjs | Apache-2.0 | `fb0c02c296f44ce0cc324ba16bd646d8773eb4a7847db4019cc4d0430db7a9b5` |
| `mediapipe/vision_wasm_internal.js` | same | https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm/vision_wasm_internal.js | Apache-2.0 | `2aa5fd3fdd3d8208cd7587df0bb19fb6925c4ea16a76dd025aedc1f64d6a6309` |
| `mediapipe/vision_wasm_internal.wasm` (not committed) | same | https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm/vision_wasm_internal.wasm | Apache-2.0 | `225bc06c0f51a9cf31fea0e9e0b0243e9e01fb5ef332cc1a7fa6656dbdfdaabf` |
| `mediapipe/blaze_face_short_range.tflite` | BlazeFace short range, float16, v1 | https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite | Apache-2.0 | `b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f` |
| `ort/ort.wasm.min.mjs` | onnxruntime-web 1.31.1 (wasm-only build) | https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs | MIT | `c21d9c326d453a4a61398270c804d5979e118540597cb0c07f7b3d64e6098234` |
| `ort/ort-wasm-simd-threaded.mjs` | same | https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.mjs | MIT | `30ed0b5cd1182ede931fea448afb567d4dc705ec957af09f108a2be5f770dac3` |
| `ort/ort-wasm-simd-threaded.wasm` (not committed) | same | https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.wasm | MIT | `4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d` |

The JS files were taken from the npm tarballs (`npm pack`), which are byte-identical to the jsDelivr URLs above.

Notes
- ONNX Runtime runs single-threaded (`numThreads = 1`), so no cross-origin isolation headers are needed.
- MediaPipe tries to POST usage logs to `https://odml.pa.googleapis.com/v1/log`. The page's Content-Security-Policy
  (`connect-src`) blocks it, which shows up as two console errors per session. Keep that CSP (ideally also as a
  response header) so nothing but `/api/v1` and the pinned CDN is ever contacted.
- `../models/face_emotion.onnx` is the project's own EfficientNet-B0 FER2013 model exported to ONNX opset 17, fp16
  weights with float32 input `input` [1,3,224,224] and output `logits` [1,7]
  (SHA-256 `1a0fc9bdace9de7c5558b4a621791c495eb319f49c7bac4f771d81903979ac0a`).
  `selftest_happy.png` / `selftest_sad.png` are single FER2013 test images used by `?selftest=1`.
