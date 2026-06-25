# Gesture Video Skipper

Control YouTube playback hands-free with your webcam. The app uses MediaPipe face landmarks to detect winks for skipping and face distance changes for automatic pause/resume when you walk away.

## Features

| Action | Gesture / Trigger | YouTube Key |
|---|---|---|
| Skip forward 10 seconds | Right wink | `L` |
| Rewind 10 seconds | Left wink | `J` |
| Auto-pause | Face gets too small or disappears | `Space` |
| Auto-resume | Face returns close enough | `Space` |

## How It Works

The app opens your webcam with OpenCV and sends each frame to MediaPipe Face Landmarker. It uses two signals from the detected face:

1. **Eye Aspect Ratio (EAR):** Measures how open each eye is. If one eye closes while the other stays open, the app treats it as a wink.
2. **Face width:** Measures the normalized distance between the leftmost and rightmost face landmarks. If your face width drops below the pause threshold, or no face is detected, the app assumes you walked away.

When a confirmed gesture or walk-away event happens, PyAutoGUI sends the matching keyboard shortcut to the focused YouTube tab.

## Requirements

- Python 3.8+
- A working webcam
- A browser tab with YouTube focused before testing controls

Install dependencies:

```bash
pip install opencv-python mediapipe pyautogui
```

## Run

From this project folder:

```bash
python app.py
```

Then:

1. Open a YouTube video.
2. Click inside the video/player area so YouTube receives keyboard shortcuts.
3. Keep the webcam preview open.
4. Wink left/right to rewind or skip.
5. Walk away, lean back, or leave the frame to auto-pause.
6. Return to your normal viewing distance to auto-resume.

Press `q` while the camera preview window is selected to quit.

## Calibration

Open `app.py` and adjust the values in `AppConfig` if detection feels too sensitive or not sensitive enough.

| Setting | What It Controls | Tuning Tip |
|---|---|---|
| `ear_closed_threshold` | How closed an eye must be to count as shut | Raise it if winks are missed. Lower it if normal blinks trigger skips. |
| `ear_open_threshold` | How open the opposite eye must be during a wink | Raise it if blinks still trigger skips. Lower it if intentional winks are missed. |
| `ear_asymmetry_min` | Minimum difference between both eyes for a wink | Raise it if blinks are mistaken for winks. Lower it for subtle winks. |
| `debounce_frames` | Consecutive frames a wink must persist before triggering | Default is `5`, which filters out most natural blinks. Increase it for fewer accidental skips. |
| `wink_cooldown_seconds` | Minimum seconds between wink actions | Default is `1.5`, which prevents one held wink from firing repeatedly. |
| `auto_pause_enabled` | Turns walk-away pause/resume on or off | Set to `False` to disable distance-based controls. |
| `pause_face_width_threshold` | Face width below which playback pauses | Raise it if you want pausing to happen sooner. Lower it if it pauses while you are still watching. |
| `resume_face_width_threshold` | Face width required to resume playback | Keep this higher than `pause_face_width_threshold` to prevent rapid toggling. |
| `distance_pause_frames` | Too-far frames needed before pausing | Increase it if small movements pause the video. |
| `no_face_pause_frames` | No-face frames needed before pausing | Increase it if brief tracking drops cause pauses. |
| `return_resume_frames` | Close-enough frames needed before resuming | Increase it if resume triggers too easily. |
| `auto_pause_cooldown_seconds` | Minimum time between auto pause/resume key presses | Increase it if playback toggles too quickly. |

The preview window shows live `Left EAR`, `Right EAR`, and `Face width` values. Use the live `Face width` number while sitting normally, leaning back, and leaving the frame to choose good pause/resume thresholds.

## Troubleshooting

| Problem | Fix |
|---|---|
| Webcam does not open | Close other apps using the camera, then run the script again. |
| YouTube does not respond | Click the YouTube player so the browser tab has focus. |
| Winks do not trigger | Increase `ear_closed_threshold`, lower `ear_open_threshold`, or lower `ear_asymmetry_min`. |
| Normal blinking skips video | Lower `ear_closed_threshold`, raise `ear_open_threshold`, raise `ear_asymmetry_min`, or increase `debounce_frames`. |
| Auto-pause triggers too soon | Lower `pause_face_width_threshold` or increase `distance_pause_frames`. |
| Auto-resume does not trigger | Lower `resume_face_width_threshold` or sit closer to your normal viewing position. |

## Notes

- The first run may download the MediaPipe face landmarker model into the `models` folder.
- PyAutoGUI sends global keyboard input, so make sure the intended browser tab is focused before testing.
- Lighting, camera angle, and distance affect detection quality.
