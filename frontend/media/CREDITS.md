# Demo video credits

`demo-2160.mp4`, `demo-1080.mp4` and `demo-poster.jpg` are a 10-second edit (hard cuts) of five free stock clips from Pexels.

**Licence:** Pexels License (https://www.pexels.com/license/). Free to use, commercial use allowed, modification allowed, attribution not required (credited here anyway). Identifiable people must not be shown in a bad light; these are acted expressions from studio "emotion" shoots.

**Content check:** the final edit was reviewed (frames sampled twice per second, plus each source clip) and is safe for work. Each person is fully dressed in casual clothes (t-shirt or sweater), head-and-shoulders framing, on a plain studio background, with no suggestive, romantic or intimate context.

| Time (s) | Expected | Model predicted (mean prob.) | Source clip | Author | Source trim |
|---|---|---|---|---|---|
| 0.0–2.0 | neutral | neutral (0.79) | https://www.pexels.com/video/woman-showing-facial-expressions-8724425/ | Tima Miroshnichenko | 7.2–9.2 s, 4096x2160 centre-cropped to 3840x2160 |
| 2.0–4.0 | happy | happy (0.77) | https://www.pexels.com/video/close-up-video-of-a-happy-woman-8724235/ | Tima Miroshnichenko | 11.0–13.0 s, 4096x2160 centre-cropped |
| 4.0–6.0 | surprised | surprised (0.79) | https://www.pexels.com/video/surprised-woman-looking-at-the-camera-8626647/ | Pavel Danilyuk | 7.6–9.6 s, 1920x1080 upscaled to 3840x2160 (highest available) |
| 6.0–8.0 | sad | sad (0.69) | https://www.pexels.com/video/a-woman-crying-8724314/ | Tima Miroshnichenko | 10.0–12.0 s, 4096x2160 centre-cropped |
| 8.0–10.0 | angry | angry (0.86) | https://www.pexels.com/video/close-up-video-of-a-woman-s-face-8724417/ | Tima Miroshnichenko | 15.0–17.0 s, 4096x2160 centre-cropped |

Author pages: https://www.pexels.com/@tima-miroshnichenko/ and https://www.pexels.com/@pavel-danilyuk/

**Verification:** the edit was sampled at 5 fps through the same pipeline the site runs (MediaPipe BlazeFace short-range detector, square crop of max(w, h) x 1.2, grayscale, 224 px, ImageNet normalisation, `models/face_emotion.onnx`). Face detection: 100% (50/50 samples) on both encodes, and all 50 samples got the expected class. The browser display smooths with an EMA of about 0.6 s, so each label changes roughly half a second after the cut.

No audio track (the source clips are silent). `timeline.json` holds the same timeline in machine-readable form.
