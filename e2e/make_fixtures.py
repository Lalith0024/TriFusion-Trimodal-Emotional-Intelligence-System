"""Build labelled fake-camera fixtures for run_live_e2e.mjs from the FER2013 test set.

Output (default: the scratch folder, never the repo):
  <out>/fer_live.mjpeg      640x480 MJPEG clip, Chrome plays it at 30 fps and loops it
  <out>/fer_live.json       manifest: image index -> label, source file, dwell, detector pre-filter stats
  <out>/tone.wav            quiet 16-bit mono tone for --use-file-for-fake-audio-capture
  <out>/classify/...        FER test images (copied, scratch only) + classify.json for --mode=classify

Each frame shows one FER2013 face (48x48 grayscale, upscaled to --size px) in the middle of the frame with
context around it, plus a column of black/white squares at the left edge encoding the image index, so the
runner knows which image is on screen at any moment regardless of where the looping fake camera started.

Run from the repo root:  venv/bin/python e2e/make_fixtures.py [--quick] [--per-class 12] [--out DIR]
"""
import argparse, glob, json, os, random, shutil, sys, wave
import numpy as np
import cv2

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.environ.get("TRIFUSION_E2E_OUT", "/private/tmp/claude-501/-Users-kasulalalithendra-Desktop-Trifusion/931860a3-801b-47a1-9244-a8d097a808e1/scratchpad/webcam/e2e/out")
CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]  # folder names = model order
MODEL_LABELS = ["angry", "disgusted", "fearful", "happy", "neutral", "sad", "surprised"]
W, H = 640, 480

# Marker: 16 cells of CELL px stacked vertically at (MX, MY). Bits: 1 0 | 10 data bits (MSB first) | 2 parity | 0 1.
MX, MY, CELL, NBITS = 8, 80, 20, 10


def marker_bits(idx):
    d = [(idx >> b) & 1 for b in range(NBITS - 1, -1, -1)]
    return [1, 0] + d + [sum(d[0::2]) & 1, sum(d[1::2]) & 1] + [0, 1]


def draw_marker(frame, idx):
    frame[MY - 4:MY + 16 * CELL + 4, MX - 4:MX + CELL + 4] = 128  # neutral grey frame so the cells have a clean edge
    for k, bit in enumerate(marker_bits(idx)):
        frame[MY + k * CELL:MY + (k + 1) * CELL, MX:MX + CELL] = 255 if bit else 0


def compose(g48, size, context):
    """Grayscale 640x480 frame with the face centred; returns (frame, (x0, y0, size))."""
    face = cv2.resize(g48, (size, size), interpolation=cv2.INTER_CUBIC)
    x0, y0 = W // 2 - size // 2, H // 2 - size // 2
    l, t, r, b = x0, y0, W - x0 - size, H - y0 - size
    if context == "flat":
        f = np.full((H, W), int(g48.mean()), np.uint8)
        f[y0:y0 + size, x0:x0 + size] = face
    elif context == "reflect":  # mirrored continuation of the face image, fading to the mean grey far away
        full = cv2.copyMakeBorder(face, t, b, l, r, cv2.BORDER_REFLECT_101).astype(np.float32)
        yy, xx = np.mgrid[0:H, 0:W]
        d = np.maximum(np.maximum(x0 - xx, xx - (x0 + size - 1)), np.maximum(y0 - yy, yy - (y0 + size - 1))).clip(0)
        a = np.clip(d / (0.15 * size), 0, 1)
        f = np.clip(full * (1 - a) + float(g48.mean()) * a, 0, 255).astype(np.uint8)
    elif context == "replicate":
        f = cv2.copyMakeBorder(face, t, b, l, r, cv2.BORDER_REPLICATE)
    else:
        raise ValueError(context)
    return f, (x0, y0, size)


def make_detector():
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    opts = vision.FaceDetectorOptions(
        base_options=mpp.BaseOptions(model_asset_path=f"{REPO}/frontend/vendor/mediapipe/blaze_face_short_range.tflite"),
        min_detection_confidence=0.5)
    det = vision.FaceDetector.create_from_options(opts)

    def detect(gray, square):
        """Largest detection, if its centre lies on the pasted face and its size is plausible."""
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))))
        if not res.detections:
            return None
        d = max(res.detections, key=lambda d: d.bounding_box.width * d.bounding_box.height)
        bb, (x0, y0, s) = d.bounding_box, square
        cx, cy = bb.origin_x + bb.width / 2, bb.origin_y + bb.height / 2
        if not (x0 <= cx <= x0 + s and y0 <= cy <= y0 + s and 0.5 <= bb.width / s <= 1.6):
            return None
        return {"score": round(float(d.categories[0].score), 3), "box": [bb.origin_x, bb.origin_y, bb.width, bb.height]}
    return detect


def python_reference(items, data_dir):
    """Training-style reference probabilities for the classify set (PIL RGB -> Resize(224) bilinear -> ImageNet
    normalisation, as torchvision ImageFolder did in training), run on the same ONNX file the browser loads."""
    try:
        import onnxruntime as ort
        from PIL import Image
    except ImportError as e:
        print(f"python reference skipped ({e}); add onnxruntime to PYTHONPATH to pin browser/Python parity")
        return None
    model = f"{REPO}/frontend/models/face_emotion.onnx"
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    mean = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)
    for it in items:
        img = Image.open(f"{data_dir}/{it['file']}").convert("RGB").resize((224, 224), Image.BILINEAR)
        x = (np.asarray(img, np.float32).transpose(2, 0, 1) / 255 - mean) / std
        logits = sess.run(["logits"], {"input": x[None]})[0][0].astype(np.float64)
        e = np.exp(logits - logits.max())
        it["python_probs"] = [round(float(v), 5) for v in e / e.sum()]
    return "onnxruntime CPU on frontend/models/face_emotion.onnx, PIL RGB bilinear 224, ImageNet norm"


def crop_reference():
    """Python view of what the app should output on a fixture frame: its own BlazeFace box -> the app's square crop
    (max side + 10% padding each side, clamped to the frame) -> area resize to 224 -> grey x3 -> ImageNet norm -> ONNX."""
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    sess = ort.InferenceSession(f"{REPO}/frontend/models/face_emotion.onnx", providers=["CPUExecutionProvider"])
    mean = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)

    def probs(jpeg_bytes, box, pad=0.10):
        g = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
        x, y, w, h = box
        s = int(round(min(max(8, max(w, h) * (1 + 2 * pad)), W, H)))
        cx = int(round(min(max(x + w / 2 - s / 2, 0), W - s))); cy = int(round(min(max(y + h / 2 - s / 2, 0), H - s)))
        crop = cv2.resize(g[cy:cy + s, cx:cx + s], (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        t = (np.repeat(crop[None], 3, 0) - mean) / std
        logits = sess.run(["logits"], {"input": t[None].astype(np.float32)})[0][0].astype(np.float64)
        e = np.exp(logits - logits.max())
        return [round(float(v), 5) for v in e / e.sum()]
    return probs


def write_wav(path, seconds, rate=48000, hz=440.0, amp=0.05):
    t = np.arange(int(seconds * rate)) / rate
    pcm = (np.sin(2 * np.pi * hz * t) * amp * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=f"{REPO}/data/raw/fer2013/test")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--per-class", type=int, default=12)
    ap.add_argument("--quick", action="store_true", help="3 per class, 10 per class for classify")
    ap.add_argument("--dwell", type=float, default=1.5, help="seconds each face stays on screen")
    ap.add_argument("--size", type=int, default=260, help="face side in px")
    ap.add_argument("--context", default="reflect", choices=["reflect", "flat", "replicate"])
    ap.add_argument("--quality", type=int, default=90, help="JPEG quality")
    ap.add_argument("--no-prefilter", action="store_true", help="keep faces the Python BlazeFace misses")
    ap.add_argument("--classify-per-class", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.quick:
        a.per_class, a.classify_per_class = 3, 10
    out = os.path.abspath(a.out)
    if out == REPO or out.startswith(REPO + os.sep):
        sys.exit(f"refusing to write fixtures inside the repo: {out}")
    os.makedirs(out, exist_ok=True)
    fps = 30  # Chrome's fake MJPEG device plays at a fixed 30 fps
    frames_per_image = max(1, round(a.dwell * fps))
    rng = random.Random(a.seed)
    detect = None if a.no_prefilter else make_detector()

    # ---- live clip: N faces per class that the Python detector finds on the composite ----
    picked, stats = {}, {}
    for ci, c in enumerate(CLASSES):
        paths = sorted(glob.glob(f"{a.data}/{c}/*.jpg"))
        if not paths:
            sys.exit(f"no images in {a.data}/{c}")
        rng.shuffle(paths)
        picked[c], tried = [], 0
        for p in paths:
            if len(picked[c]) == a.per_class:
                break
            tried += 1
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            frame, sq = compose(g, a.size, a.context)
            draw_marker(frame, 0)
            det = detect(frame, sq) if detect else None
            if detect and det is None:
                continue
            picked[c].append((p, det))
        stats[c] = {"tried": tried, "kept": len(picked[c]), "hit_rate": round(len(picked[c]) / tried, 3)}
    order = [(ci, *picked[c][k]) for k in range(a.per_class) for ci, c in enumerate(CLASSES) if k < len(picked[c])]
    images, clip = [], f"{out}/fer_live.mjpeg"
    ref = crop_reference() if detect else None
    with open(clip, "wb") as fh:
        for idx, (ci, p, det) in enumerate(order):
            frame, _ = compose(cv2.imread(p, cv2.IMREAD_GRAYSCALE), a.size, a.context)
            draw_marker(frame, idx)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, a.quality])
            assert ok
            fh.write(buf.tobytes() * frames_per_image)  # identical frames: the device still emits 30 fps
            images.append({"index": idx, "label": MODEL_LABELS[ci], "class_index": ci,
                           "source": os.path.relpath(p, REPO), "python_detection": det,
                           **({"python_crop_probs": ref(buf.tobytes(), det["box"])} if ref and det else {})})
    seconds = len(order) * frames_per_image / fps
    write_wav(f"{out}/tone.wav", min(seconds, 30))
    manifest = {
        "kind": "fer_live", "video": os.path.basename(clip), "audio": "tone.wav", "width": W, "height": H, "fps": fps,
        "dwell_s": frames_per_image / fps, "frames_per_image": frames_per_image, "duration_s": seconds,
        "face_size_px": a.size, "context": a.context, "jpeg_quality": a.quality, "seed": a.seed,
        "labels": MODEL_LABELS,
        "marker": {"x": MX, "y": MY, "cell": CELL, "cells": 16, "data_bits": NBITS,
                   "layout": "1 0 | data MSB first | parity(even-position data bits) parity(odd-position data bits) | 0 1"},
        "prefilter": None if a.no_prefilter else {"detector": "frontend/vendor/mediapipe/blaze_face_short_range.tflite (Python Tasks API, IMAGE mode, min conf 0.5)", "per_class": stats},
        "images": images,
    }
    with open(f"{out}/fer_live.json", "w") as fh:
        json.dump(manifest, fh, indent=1)

    # ---- classify set: plain test images, served to the page by the runner ----
    cdir = f"{out}/classify"
    shutil.rmtree(cdir, ignore_errors=True)
    citems = []
    for ci, c in enumerate(CLASSES):
        paths = sorted(glob.glob(f"{a.data}/{c}/*.jpg"))
        random.Random(a.seed + 1 + ci).shuffle(paths)
        os.makedirs(f"{cdir}/{c}", exist_ok=True)
        for p in paths[:a.classify_per_class]:
            shutil.copyfile(p, f"{cdir}/{c}/{os.path.basename(p)}")
            citems.append({"file": f"{c}/{os.path.basename(p)}", "label": MODEL_LABELS[ci], "class_index": ci, "source": os.path.relpath(p, REPO)})
    ref = python_reference(citems, a.data)
    with open(f"{cdir}/classify.json", "w") as fh:
        json.dump({"kind": "classify", "labels": MODEL_LABELS, "python_reference": ref, "items": citems}, fh, indent=1)

    mb = os.path.getsize(clip) / 1e6
    print(f"clip     {clip}  {len(order)} faces x {manifest['dwell_s']:.2f} s = {seconds:.1f} s, {mb:.1f} MB")
    if manifest["prefilter"]:
        tried = sum(s["tried"] for s in stats.values()); kept = sum(s["kept"] for s in stats.values())
        print(f"prefilter python BlazeFace hit rate on composites: {kept}/{tried} = {kept / tried:.3f}  " +
              " ".join(f"{c}:{s['kept']}/{s['tried']}" for c, s in stats.items()))
    print(f"manifest {out}/fer_live.json")
    print(f"classify {cdir}/classify.json  {len(citems)} images")
    print(f"audio    {out}/tone.wav")


if __name__ == "__main__":
    main()
