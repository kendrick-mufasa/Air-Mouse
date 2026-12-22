# Air Mouse

Control your Windows mouse with hand gestures, using only a webcam. Built with Python, OpenCV and MediaPipe.

## Download

[Download AirMouse.exe](https://github.com/kendrick-mufasa/Air-Mouse/releases/latest/download/AirMouse.exe)

Windows only. The app is unsigned, so Windows may warn about it or block it.
## Requirements

- Windows
- A webcam
- Python 3.11

## Setup

```powershell
git clone https://github.com/kendrick-mufasa/air-mouse.git
cd air-mouse
py -3.11 -m venv .venv311
.venv311\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## Gestures

Point with only your index finger for a moment to start.

| Action | Gesture |
|---|---|
| Move the cursor | Point with your index finger |
| Left click | Pinch thumb and index finger |
| Double click | Pinch thumb and index finger twice |
| Drag and drop | Hold the thumb and index pinch for 1.5 seconds, move, then open |
| Right click | Pinch thumb and middle finger |
| Resize a window | Put the cursor near a window edge or corner, hold a thumb and ring finger pinch, then move |
| Scroll up and down | Raise index and middle fingers, then move your hand up or down |
| Scroll sideways | Open your whole hand, then move it left or right |

## Keys

With the camera window selected:

- `l` turns low-light mode on or off
- `q` quits

## Settings

Sensitivity, scroll speed, hold times and smoothing values such as `DEAD_ZONE` are at the top of `main.py`.

## Note

While it runs, Air Mouse raises the Windows double-click time so that two pinches count as a double click. The original value is restored when you quit normally.
