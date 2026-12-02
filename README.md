# gesture-filter

Frame a region of the webcam image with your fingers, and a live effect (pixelate, blur, ASCII, ...) is applied only inside it.

The 4 corners come from the **thumb and index fingertips of both hands**, tracked with [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python main.py
```

The hand model (`models/hand_landmarker.task`, ~8 MB) is downloaded automatically on first run.

## Controls

### Gestures

| Gesture                                              | Action                       |
|------------------------------------------------------|------------------------------|
| both hands, thumb + index tips                        | the 4 corners of the frame   |
| 👌 OK sign with either hand (thumb + index touching, other fingers straight) | next effect |
| ✊ fist held for ½ s (a ring fills up)                 | lock / unlock the frame - once locked you can drop your hands |

While a gesture is being made the frame stays still, so curling your fingers doesn't warp it.

### Keys

| Key       | Action                                  |
|-----------|-----------------------------------------|
| `1`-`9`, `0` | pick effect                          |
| `n` / `b` | next / previous effect                  |
| `i`       | invisible effect (press again: cloak)   |
| `c`       | capture the empty background (4 s countdown) |
| `[` / `]` | smaller / bigger pixel, cell, blur size |
| `l`       | lock / unlock the frame                 |
| `f`       | soft (feathered) edges on / off         |
| `e`       | low-light boost on / off                |
| `g`       | gestures on / off                       |
| `d`       | show what the hand detector sees        |
| `m`       | toggle mirror                           |
| `t`       | toggle fingertip markers                |
| `s`       | save a screenshot to `screenshots/`     |
| `q` / Esc | quit                                    |

Effects: `pixelate`, `blur`, `ascii`, `b&w`, `invert`, `thermal`, `glitch`, `edges`, `crt`, `mirror`, `invisible`, `cloak`.

## Invisibility

`invisible` and `cloak` need a photo of the empty background (a "clean plate"):

1. Put the camera somewhere it won't move.
2. Press `c` and step out of the shot. After a 4 s countdown, 15 frames are averaged into the background.
3. Pick `invisible` (`i`) and frame yourself - whatever is inside the frame is replaced by the empty background.

Webcams keep changing exposure and white balance, so the background patch is colour-matched every frame to the live pixels just outside the frame, and the soft edges hide the seam.

`cloak` (press `i` again) is the Predator version: the background is bent along the outlines of whatever is in front of it, so you look like moving glass.

Trick: frame a spot, lock it with a fist, drop your hands and walk into it.

## Low light

When the scene is dark (the `light` value in the HUD is below 110), the copy of the frame sent to the hand detector is brightened (gamma) and given local contrast (CLAHE). The image you see is unchanged; press `d` to see the detector's view. If hands are still missed, try `--confidence 0.3`; if it starts seeing hands that aren't there, raise it.

The webcam itself also drops to ~15 fps in the dark (longer exposure), which blurs fast movement - more light is still the best fix.

## Options

```bash
python main.py --camera 1            # another webcam
python main.py --width 1920 --height 1080
python main.py --no-mirror
python main.py --size 24             # starting cell size
python main.py --confidence 0.3      # detection threshold (default 0.4)
```

## How it works

- `tracker.py` – `HandTracker` runs MediaPipe on each frame (through `LowLightBoost` when it's dark) and returns the 21 landmarks per hand. `QuadTracker` takes the 4 fingertips, matches them to the previous frame's corners, smooths them (adaptive: steady when still, instant when moving fast), sorts them around their centre so the shape never self-crosses, and keeps it alive ~0.3 s if a hand flickers out.
- `gestures.py` – OK-sign and fist detection from the landmarks (finger folded = tip closer to the wrist than its middle joint), with debouncing so one gesture fires once.
- `invisibility.py` – background capture, colour matching and the `invisible` / `cloak` effects.
- `effects.py` – each effect is `fn(roi, size) -> image`. `apply_in_quad` runs it on the bounding box of the quad (snapped to a global grid so pixel/ASCII cells don't "swim") and copies the result back through a polygon mask.
- `main.py` – camera loop, drawing, HUD and keyboard.

Adding an effect = write a function in `effects.py` and add it to `EFFECTS`.
