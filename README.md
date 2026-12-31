<img src="assets/cover.png" alt="Hand Drive: control PC games with hand gestures">

# Hand Drive

Turn a regular webcam into a game controller. Hand Drive tracks your hand in real time and converts your gestures into **W A S D** key presses, so you can drive in a PC game without touching the keyboard.

## Controls

| Gesture | Keys | Action |
|---|---|---|
| Open hand, middle of the frame | `W` | Drive forward |
| Open hand, left side | `W` + `A` | Steer left |
| Open hand, right side | `W` + `D` | Steer right |
| Closed fist | `S` | Brake / reverse |
| No hand in view | none | All keys released |

## Run it

Requires Python 3.10+ and a webcam.

```bash
git clone https://github.com/Mohammed-El-Shayeb/Hand-Drive.git
cd Hand-Drive
pip install -r requirements.txt
```

Try it first without pressing any keys:

```bash
python hand_drive.py --preview
```

Then open your game and run:

```bash
python hand_drive.py
```

The hand tracking model is downloaded once, on the first run. Press **Q** or **Esc** in the camera window to quit. If you have more than one camera, add `--camera 1`.

## How it works

1. **OpenCV** reads and mirrors the webcam frame.
2. **MediaPipe Hand Landmarker** finds 21 points on the hand.
3. A finger counts as open when its tip is farther from the wrist than its middle joint. This works whichever way the hand is rotated.
4. The palm position chooses the steering zone: left, straight or right.
5. **pynput** holds and releases the matching keys.

## Good to know

- Use it in single-player games. Some online games block simulated input or treat it as cheating.
- Good lighting and a plain background make tracking steadier.
- On macOS, allow your terminal under *Privacy & Security → Accessibility*.

## Author

**Mohammed El-Shayeb (محمد الشايب)**, Computer Vision & AI Engineer

[mohammed-el-shayeb.com](https://mohammed-el-shayeb.com) · [LinkedIn](https://www.linkedin.com/in/mohammed-el-shayeb) · [GitHub](https://github.com/Mohammed-El-Shayeb)
