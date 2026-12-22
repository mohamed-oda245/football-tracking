#!/usr/bin/env python3
"""Figures from tracks.csv: heat map, trajectories, players over time."""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, "tracks.csv"))))
counts = np.load(os.path.join(HERE, "counts.npy"))
summary = json.load(open(os.path.join(HERE, "summary.json")))
fps_eff = summary["effective_fps"]

paths = {}
for r in rows:
    paths.setdefault(int(r["track"]), []).append(
        (float(r["cx"]), float(r["cy"]), float(r["t"])))
lengths = {k: len(v) for k, v in paths.items()}
stable = [k for k, v in sorted(lengths.items(), key=lambda kv: -kv[1])
          if v >= 0.5 * summary["frames_processed"]]

# --- heat map over a frame from the clip
xs = np.array([p[0] for v in paths.values() for p in v])
ys = np.array([p[1] for v in paths.values() for p in v])
W, H = summary["resolution"]
heat, xe, ye = np.histogram2d(xs, ys, bins=[96, 30], range=[[0, W], [0, H]])
cap = cv2.VideoCapture(os.path.join(HERE, "raw", "clip.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, 150)
ok, frame = cap.read()
cap.release()
fig, ax = plt.subplots(figsize=(12, 6.4))
ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), extent=[0, W, H, 0])
masked = np.ma.masked_where(heat.T == 0, heat.T)
im = ax.imshow(masked, origin="upper", extent=[0, W, H, 0], cmap="inferno",
               alpha=0.72, aspect="auto")
ax.set_xlim(0, W); ax.set_ylim(H, 0)
ax.set_title(f"Where the tracked players were: {summary['clip_seconds']} s clip, "
             f"{summary['frames_processed']} frames at {fps_eff:.0f} Hz, {len(xs)} positions",
             fontsize=11)
ax.set_xlabel("x, pixels (1920 wide)")
ax.set_ylabel("y, pixels (1080 high)")
cb = fig.colorbar(im, ax=ax, shrink=0.85)
cb.set_label("positions in a 20x36 px cell")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "heatmap.png"), dpi=150)
plt.close(fig)

# --- trajectories of the stable tracks, drawn on a frame from the clip
cap = cv2.VideoCapture(os.path.join(HERE, "raw", "clip.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, 150)
ok, frame = cap.read()
cap.release()
s = 0.65
img = cv2.resize(frame, None, fx=s, fy=s)
cmap = plt.get_cmap("tab10")
for i, tid in enumerate(stable[:9]):
    pts = np.array([(p[0] * s, p[1] * s) for p in paths[tid]], dtype=np.int32)
    col = tuple(int(c * 255) for c in cmap(i)[:3][::-1])
    cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)
    cv2.circle(img, tuple(pts[-1]), 4, col, -1)
    cv2.putText(img, f"t{tid}", tuple(pts[-1] + np.array([4, -4])),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
cv2.imwrite(os.path.join(HERE, "trajectories.png"), img)

# --- players per processed frame
fig, ax = plt.subplots(figsize=(11, 3.2))
t = np.arange(len(counts)) / fps_eff
ax.plot(t, counts, color="#2f5d8a", lw=1.4)
ax.fill_between(t, counts, color="#2f5d8a", alpha=0.18)
ax.set_title("Tracked players per processed frame", fontsize=11)
ax.set_xlabel("seconds into the clip")
ax.set_ylabel("players")
ax.set_ylim(0, max(counts) + 4)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "players_over_time.png"), dpi=150)
print("wrote heatmap.png, trajectories.png, players_over_time.png")
print("stable tracks:", stable)
