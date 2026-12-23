# football-tracking

[![checks](https://github.com/mohamed-oda245/football-tracking/actions/workflows/checks.yml/badge.svg)](https://github.com/mohamed-oda245/football-tracking/actions/workflows/checks.yml)

Player detection and tracking on a real football clip, on CPU, with no GPU, no
model key and no paid service. Every number below comes from the committed run:
`detections.csv` (every raw detection), `tracks.csv` (every tracked position),
`summary.json` (the run's own record) and the figures.

## The clip and its licence

`raw/clip.mp4` — "Match de football France-Allemagne - 16 octobre 2018 - Phase
de jeu (1)", uploaded to Wikimedia Commons by the user *Like tears in rain*,
licensed **CC BY-SA 4.0**, own work. Source:
<https://commons.wikimedia.org/wiki/File:Match_de_football_France-Allemagne_-_16_octobre_2018_-_Phase_de_jeu_(1).ogv>

1920x1080, 30 fps, 16.93 seconds. The file committed here is that original
re-encoded to H.264 (508 frames, 9 MB instead of 42 MB) with no cropping and no
frame-rate change; the licence and the attribution below cover the re-encode. It is a France v Germany Nations
League match filmed from the stand, so the pitch is a band across the lower half
of the frame and the crowd fills the rest. That is the honest reason the pitch
gate below exists. The clip stays under CC BY-SA 4.0; the code in this repo is
separate from it.

## What runs

- **Detector**: YOLOv8n, COCO person class, through ultralytics on torch CPU
  with a single thread, `imgsz=960`, `conf=0.10`.
- **Pitch gate**: a detection counts only if its box is 14-80 px tall, its
  bottom edge is above y=1000, and at least 35% of a 20x18 px patch under the
  box is green in HSV. That removes the crowd, the photographers on the blue
  track and the spectators in the foreground, and it survives the camera pan.
- **Camera motion**: frame-to-frame translation from phase correlation on the
  pitch band (the whole frame is dominated by the static crowd, which pins the
  estimate at zero). Measured mean shift: 1.39 px in x, 1.67 px in y per
  processed frame.
- **Tracker**: greedy two-stage matching — confident detections first, then the
  rest — scoring IoU against the motion-compensated prediction, with a
  centre-distance fallback at 1.5 box heights, track ageing of 15 processed
  frames and a minimum of 3 hits before a track is written.
- **Sampling**: every second frame, so 15 Hz over the 30 fps clip.

## Results from the committed run

| Quantity | Value |
| --- | --- |
| frames processed | 254 of 508 (every 2nd frame) |
| wall time | 26.65 s |
| throughput, whole pipeline | 9.53 processed frames/s = 0.64x real time |
| throughput, detector only | 11.54 frames/s |
| detections kept after the gates | 3,818 |
| detections dropped by the height/bottom band | 6,596 |
| detections dropped by the green gate | 1,165 |
| tracks written | 56 |
| tracks covering at least half the clip | 9 |
| players tracked per frame, mean | 19.06 |
| players tracked per frame, max | 24 |
| longest track | 250 of 254 frames |

![heat map](heatmap.png)

![trajectories](trajectories.png)

![players over time](players_over_time.png)

`annotated.mp4` is the same run drawn on the video: 1280x720, 15 fps, one box
and one id per tracked player.

## The table is checked

`tests/test_summary.py` compares every row of the table above with the committed `summary.json`, checks the summary against itself (kept detections per processed frame, tracks written no more than tracks created, the real-time factor from the stride, the longest track inside the clip), and confirms each number still appears in this README. `.github/workflows/checks.yml` runs it on every push. It does not re-run the pipeline: that needs torch and the video, and the run behind these numbers is the committed one.

Before the badge went up the check was shown to fail: `tracks_written` changed from 56 to 57 in `summary.json` failed "tracks written", with the README left untouched. The break sat in the run's record, not in a number the check also holds.

## What this does not establish

- **No pitch calibration, so no metres.** Every distance here is in pixels of
  the 1920x1080 frame, and the camera pans, so pixel positions are frame
  coordinates rather than pitch coordinates. A speed in m/s would need a
  homography from at least four pitch landmarks; that is not attempted, and
  nothing in this repo should be read as a distance covered.
- **No ground truth, so no MOTA or IDF1.** Nobody annotated this clip. Tracker
  quality is described only by continuity: how many tracks survive, how long
  they last. Identity switches are not counted because there is no reference to
  count them against.
- **The detector misses players it cannot see.** Small, occluded and
  motion-blurred players drop below `conf=0.10` at 960 px. 19.06 players per
  frame against 22 on the pitch plus officials is the size of that gap.
- **False positives survive the gates.** A steward in a high-visibility vest on
  the touchline was boxed in early frames before the bottom-band rule was added;
  the rule is a threshold, not a proof.
- **One clip, one camera, one match.** Nothing here is a benchmark.
- **Not real time.** 0.64x real time on a single CPU thread at 960 px. Dropping
  to 640 px runs at about 2x that speed and misses more small players; the
  tradeoff is measured in the two runs behind this README, and 960 was chosen
  for recall.
- **One run, not a fresh re-run.** The numbers above come from the committed
  artefacts and the run's own `summary.json`. The pipeline was not re-executed
  for publication, so this is the record of one run checked against its
  outputs, not a second run that reproduced them.

## Reproduce

```
pip install --user torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install --user ultralytics opencv-python-headless
python3 pipeline.py     # -> detections.csv, tracks.csv, summary.json, annotated.mp4, counts.npy
python3 figures.py      # -> heatmap.png, trajectories.png, players_over_time.png
```

`yolov8n.pt` downloads itself on the first run (6 MB) and is not committed. The
clip is committed in `raw/`, so the pipeline needs no network after that.

## Files

- `pipeline.py` — detection, pitch gate, camera-motion estimate, tracker, CSV and video output
- `figures.py` — heat map, trajectory plot, players-per-frame plot
- `detections.csv` — frame, time, box, confidence, green share for every kept detection
- `tracks.csv` — frame, time, track id, centre, size for every tracked position
- `summary.json` — the run record quoted above
- `annotated.mp4`, `heatmap.png`, `trajectories.png`, `players_over_time.png` — the outputs
- `counts.npy` — tracked players per processed frame, the series behind `players_over_time.png`
## Licence

MIT, Copyright (c) 2026 Mohamed Ouda. See `LICENSE`. That covers the code in this repo, not the clip.

`raw/clip.mp4` stays under CC BY-SA 4.0: "Match de football France-Allemagne - 16 octobre 2018 - Phase de jeu (1)" by *Like tears in rain*, via Wikimedia Commons. Any reuse or redistribution of the clip keeps that licence and that attribution.

