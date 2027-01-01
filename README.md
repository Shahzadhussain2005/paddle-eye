# paddle-eye: table tennis video analysis

Takes video from a fixed side camera. The goal is an annotated video and a JSON event log
(ball track, bounces, strokes, point winner, score).

Status: setup, table calibration and ball tracking are built. Events, strokes, scoring and
visuals are not built yet. Singles comes first; doubles is planned and untested.

See [ROADMAP.md](ROADMAP.md) for the plan and the next step.

## Setup (Windows PowerShell)

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m pytest

## Data

    .venv\Scripts\python scripts\download_data.py                    # test_2 only, 225 MB
    .venv\Scripts\python scripts\download_data.py game_4 --dry-run   # sizes and free space only

Videos go to `data/raw/`, annotations to `data/annotations/<video>/`. The script stops if the
download would leave less than 10 GB free. The full set is about 35 GB.

Train on `game_*`; keep `test_*` for evaluation.

### Annotation format, as found in test_2

- `ball_markup.json`: frame number to `{"x", "y"}` in 1920x1080 pixels. `(-1, -1)` means the ball
  is labelled absent. Only frames around events are labelled (779 of 3600).
- `events_markup.json`: frame number to `bounce`, `net` or `empty_event`.
- `net` seems to mark the ball **crossing** the net line, not hitting the net: the ball moves
  smoothly through these frames, in one case far above the net. Do not use it as net-hit truth.
- `segmentation_masks/<frame>.png`: 320x128, one class per channel (in OpenCV's BGR order:
  scoreboard, people, table).

## Table calibration

    .venv\Scripts\python scripts\calibrate_table.py data\raw\test_2.mp4
    .venv\Scripts\python scripts\check_calibration.py data\raw\test_2.mp4

Click six points in the order the window asks for: near left, near right, far right and far left
corners (outer edge of the white lines), then the top of the net at the near and far posts.
Drag a point or use the arrow keys to adjust it, then press Enter to save.

The result is `calibration/<video>.json`. Table coordinates are metres: x is 0 to 2.74 from left to
right, y is 0 to 1.525 from the near side to the far side. The homography holds only for points on
the table surface, so a ball in the air does not map to its true position.

## Ball tracking

Needs two downloads that are not in this project:

    git clone https://github.com/cogsys-tuebingen/blurball third_party/blurball

Weights go to the paths listed in `MODELS` in `ttvision/ball_model.py`. The BlurBall file in use
came from a third-party copy (github.com/balbiwallravin-bit/blurball, models/blurball_best.pth,
SHA-256
3545206c7155194ea654899d33579c88c9fd8e82c632cbdbae3b0c0ec3f2985f) because the authors' server was unreachable on 2027-01-01. It has not
been compared with the official file. The WASB tennis file is from the official WASB model zoo.

    .venv\Scripts\python scripts\track_ball.py data\raw\test_2.mp4
    .venv\Scripts\python scripts\evaluate_ball.py outputs\test_2\ball_blurball.json
    .venv\Scripts\python scripts\render_ball.py outputs\test_2\ball_blurball.json

Measured on test_2 only (773 frames with a labelled ball), authors' default settings. A prediction
in the wrong place counts against both precision and recall.

| Model | Tolerance | Precision | Recall |
|---|---|---|---|
| BlurBall | 5 px | 0.959 | 0.917 |
| BlurBall | 10 px | 0.996 | 0.952 |
| WASB, tennis weights | 10 px | 0.967 | 0.038 |

Only 6 frames are labelled "no ball", so precision says little about false detections between
rallies. Known weak spots: a slow ball (25 of the 34 misses) and the moment of a racket hit (8).

## Licence of the data

OpenTTGames and the extended labels (https://github.com/moamal01/table_tennis_data) are
CC BY-NC-SA 4.0: non-commercial use, with attribution. Cite Voeikov et al., "TTNet: Real-time
temporal and spatial video analysis of table tennis", CVPR Workshops 2020.
