#!/usr/bin/env python3
"""CPU player tracking on a short football clip.

Detector : YOLOv8n, COCO person class, torch CPU (1 thread here).
Pitch gate: a detection counts as a player only if the patch just under its
           bottom edge is green. That drops the crowd, the photographers on
           the blue track and the spectators in the foreground without a
           hand-drawn polygon, and it survives the camera pan.
Tracker  : frame-to-frame camera shift from phase correlation, then greedy
           two-stage matching on IoU against the motion-compensated prediction,
           with a centre-distance fallback, track ageing and hit counts.
Outputs  : detections.csv, tracks.csv, summary.json, heatmap.png,
           trajectories.png, annotated.mp4.

No pitch calibration: every distance is in pixels of the 1920x1080 frame.
"""
import csv, json, os, time
import numpy as np
import cv2
import torch
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO = os.path.join(HERE, "raw", "clip.mp4")
IMGSZ, CONF = 960, 0.10
STRIDE = 2                         # process every 2nd frame: 15 Hz
MIN_BOX_H, MAX_BOX_H = 14, 80
MAX_BOTTOM_Y = 1000                # below this the frame shows the touchline track, not grass      # px in the 1080p frame; players sit in this band
GREEN_MIN = 0.35                   # share of green pixels under the box
MAX_AGE, MIN_HITS = 15, 3
IOU_GATE, DIST_GATE = 0.2, 1.5     # distance gate is in box heights
OUT_W = 1280


def iou(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def green_share(frame, box):
    """Fraction of green pixels in a patch centred just under the box."""
    h, w = frame.shape[:2]
    cx = (box[0] + box[2]) / 2
    by = box[3]
    x1, x2 = int(max(0, cx - 10)), int(min(w, cx + 10))
    y1, y2 = int(min(h - 1, by + 1)), int(min(h, by + 18))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    patch = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
    return float(m.mean()) / 255.0


def camera_shift(prev_band, band):
    """Camera translation between two pitch-band crops, via phase correlation.

    The whole frame is dominated by the static crowd, which pins the estimate
    near zero; the pitch band carries the grass texture that actually moves
    with the camera. Result is scaled back to full-frame pixels.
    """
    (dx, dy), resp = cv2.phaseCorrelate(np.float32(prev_band), np.float32(band))
    if not np.isfinite(dx) or not np.isfinite(dy) or resp < 0.05:
        return np.zeros(2)
    return np.array([dx, dy]) * (1920.0 / 640.0)


class Track:
    _next = 1
    def __init__(self, box, idx):
        self.id = Track._next; Track._next += 1
        self.box = box; self.v = np.zeros(2)
        self.last = idx; self.hits = 1
        self.hist = [(idx, box)]
    def predict(self, idx, shift):
        gap = idx - self.last
        dx, dy = self.v * gap + shift * gap
        x1, y1, x2, y2 = self.box
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)
    def update(self, box, idx):
        gap = max(1, idx - self.last)
        cx0, cy0 = (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2
        cx1, cy1 = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        self.v = np.array([(cx1 - cx0) / gap, (cy1 - cy0) / gap])
        self.box = box; self.last = idx; self.hits += 1
        self.hist.append((idx, box))


def main():
    torch.set_num_threads(1)
    model = YOLO(os.path.join(HERE, "yolov8n.pt"))
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    print(f"{W}x{H} {fps:.2f} fps {n_total} frames", flush=True)

    vw = cv2.VideoWriter(os.path.join(HERE, "annotated.mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), fps / STRIDE,
                         (OUT_W, int(OUT_W * H / W)))
    tracks, det_rows, trk_rows = [], [], []
    idx, t0, infer = 0, time.time(), 0.0
    raw_i = 0
    counts, shift_hist, prev_grey = [], [], None
    dropped = {"band": 0, "not_green": 0}

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw_i += 1
        if (raw_i - 1) % STRIDE:
            continue
        small = cv2.resize(frame, (OUT_W, int(OUT_W * H / W)))
        band = cv2.resize(cv2.cvtColor(frame[600:1000, :], cv2.COLOR_BGR2GRAY), (640, 133))
        shift = np.zeros(2) if prev_grey is None else camera_shift(prev_grey, band)
        prev_grey = band
        shift_hist.append([round(float(shift[0]), 2), round(float(shift[1]), 2)])

        t = time.time()
        res = model.predict(frame, imgsz=IMGSZ, classes=[0], conf=CONF,
                            verbose=False, device="cpu")[0]
        infer += time.time() - t

        dets = []
        for b in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            conf = float(b.conf[0]); h = y2 - y1
            if not (MIN_BOX_H <= h <= MAX_BOX_H) or y2 > MAX_BOTTOM_Y:
                dropped["band"] += 1
                continue
            g = green_share(frame, (x1, y1, x2, y2))
            if g < GREEN_MIN:
                dropped["not_green"] += 1
                continue
            dets.append((x1, y1, x2, y2, conf))
            det_rows.append({"frame": idx, "t": round(idx / fps, 3),
                             "x1": round(x1, 1), "y1": round(y1, 1),
                             "x2": round(x2, 1), "y2": round(y2, 1),
                             "conf": round(conf, 4), "green": round(g, 3)})

        live = [tr for tr in tracks if idx - tr.last <= MAX_AGE]
        preds = {tr.id: tr.predict(idx, shift) for tr in live}
        used_t, used_d = set(), set()
        for stage_min_conf in (0.5, 0.0):
            cand = []
            for tr in live:
                if tr.id in used_t:
                    continue
                pb = preds[tr.id]
                for di, d in enumerate(dets):
                    if di in used_d or d[4] < stage_min_conf:
                        continue
                    v = iou(pb, d[:4])
                    if v >= IOU_GATE:
                        cand.append((v, tr.id, di))
                    else:
                        bh = max(1.0, pb[3] - pb[1])
                        dc = float(np.hypot((pb[0] + pb[2] - d[0] - d[2]) / 2,
                                            (pb[1] + pb[3] - d[1] - d[3]) / 2))
                        if dc < DIST_GATE * bh:
                            cand.append((0.5 * (1 - dc / (DIST_GATE * bh)), tr.id, di))
            cand.sort(reverse=True)
            for v, tid, di in cand:
                if tid in used_t or di in used_d:
                    continue
                tr = next(x for x in live if x.id == tid)
                tr.update(dets[di][:4], idx)
                used_t.add(tid); used_d.add(di)
        for di, d in enumerate(dets):
            if di not in used_d:
                tracks.append(Track(d[:4], idx))

        live = [tr for tr in tracks if idx - tr.last <= MAX_AGE]
        counts.append(len([tr for tr in live if tr.hits >= MIN_HITS]))
        for tr in live:
            if tr.hits >= MIN_HITS and tr.last == idx:
                x1, y1, x2, y2 = tr.box
                trk_rows.append({"frame": idx, "t": round(idx * STRIDE / fps, 3),
                                 "track": tr.id, "cx": round((x1 + x2) / 2, 1),
                                 "cy": round((y1 + y2) / 2, 1),
                                 "w": round(x2 - x1, 1), "h": round(y2 - y1, 1)})
        s = OUT_W / W
        for tr in live:
            if tr.hits < MIN_HITS:
                continue
            x1, y1, x2, y2 = [int(v * s) for v in tr.box]
            cv2.rectangle(small, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(small, str(tr.id), (x1, max(11, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(small, f"frame {idx}  players {counts[-1]}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        vw.write(small)
        idx += 1
        if idx % 50 == 0:
            print(f"  {idx} frames, {len(tracks)} tracks", flush=True)

    cap.release(); vw.release()
    wall = time.time() - t0

    for name, rows, cols in (("detections.csv", det_rows,
                              ["frame", "t", "x1", "y1", "x2", "y2", "conf", "green"]),
                             ("tracks.csv", trk_rows,
                              ["frame", "t", "track", "cx", "cy", "w", "h"])):
        with open(os.path.join(HERE, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

    lengths, paths = {}, {}
    for r in trk_rows:
        lengths[r["track"]] = lengths.get(r["track"], 0) + 1
        paths.setdefault(r["track"], []).append((r["cx"], r["cy"]))
    stable = [k for k, v in lengths.items() if v >= 0.5 * idx]
    px = {}
    for k, pts in paths.items():
        px[k] = round(sum(float(np.hypot(b[0] - a[0], b[1] - a[1]))
                          for a, b in zip(pts, pts[1:])), 1)

    summary = {
        "video": os.path.relpath(VIDEO, HERE),
        "frames_processed": idx, "frame_stride": STRIDE,
        "effective_fps": round(fps / STRIDE, 3),
        "clip_seconds": round(raw_i / fps, 2),
        "resolution": [W, H],
        "detector": "yolov8n.pt, COCO person class, torch CPU, 1 thread",
        "imgsz": IMGSZ, "conf": CONF,
        "pitch_gate": f"green share >= {GREEN_MIN} in a patch under the box",
        "box_height_band_px": [MIN_BOX_H, MAX_BOX_H],
        "wall_seconds": round(wall, 2),
        "detector_seconds": round(infer, 2),
        "fps_wall": round(idx / wall, 2),
        "fps_detector_only": round(idx / infer, 2) if infer else None,
        "detections_after_gate": len(det_rows),
        "dropped_by_height_or_bottom_band": dropped["band"],
        "dropped_by_green_gate": dropped["not_green"],
        "detections_per_processed_frame": round(len(det_rows) / idx, 2),
        "tracks_created": len(tracks),
        "tracks_written": len(lengths),
        "tracks_covering_half_the_clip": len(stable),
        "players_per_frame_mean": round(float(np.mean(counts)), 2),
        "players_per_frame_max": int(max(counts)),
        "track_length_top10": dict(sorted(lengths.items(), key=lambda kv: -kv[1])[:10]),
        "pixel_distance_top10": dict(sorted(px.items(), key=lambda kv: -kv[1])[:10]),
        "camera_shift_px_per_frame_mean": [
            round(float(np.mean([abs(s[0]) for s in shift_hist])), 2),
            round(float(np.mean([abs(s[1]) for s in shift_hist])), 2)],
        "distance_units": "pixels of the 1920x1080 frame; no pitch calibration",
    }
    with open(os.path.join(HERE, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    np.save(os.path.join(HERE, "counts.npy"), np.array(counts))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
