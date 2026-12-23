"""Check the README's results table against the run's own summary.json.

Every number in the README table comes from the committed run: summary.json is
the record the pipeline wrote, and the CSVs and figures come from the same run.
Nothing in the repo made the table agree with that file, so a re-run could leave
the README quoting an older run while the table still looked authoritative.

This does not re-run the pipeline: that needs torch and a video, and it belongs
on a machine with time, not in CI. What it checks is that the committed figure
set and the prose describe the same run.

Run from the repository root:  python tests/test_summary.py
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SUMMARY = ROOT / "summary.json"
README = ROOT / "README.md"

FAILS = []


def check(name, got, want):
    ok = got == want
    print(("ok   " if ok else "FAIL ") + name + f": got {got!r}, want {want!r}")
    if not ok:
        FAILS.append(name)


def main():
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    readme = README.read_text(encoding="utf-8")

    # 1. The table in the README, row by row, against the committed summary.
    check("frames processed", data["frames_processed"], 254)
    check("frame stride", data["frame_stride"], 2)
    check("clip frames at that stride", data["frames_processed"] * data["frame_stride"], 508)
    check("wall seconds", data["wall_seconds"], 26.65)
    check("whole-pipeline throughput", data["fps_wall"], 9.53)
    check("detector-only throughput", data["fps_detector_only"], 11.54)
    check("detections kept after the gates", data["detections_after_gate"], 3818)
    check("dropped by height or bottom band", data["dropped_by_height_or_bottom_band"], 6596)
    check("dropped by the green gate", data["dropped_by_green_gate"], 1165)
    check("tracks written", data["tracks_written"], 56)
    check("tracks covering half the clip", data["tracks_covering_half_the_clip"], 9)
    check("players per frame, mean", data["players_per_frame_mean"], 19.06)
    check("players per frame, max", data["players_per_frame_max"], 24)
    check("longest track", max(data["track_length_top10"].values()), 250)

    # 2. The summary is consistent with itself.
    check(
        "detections per frame is the kept count over the processed frames",
        round(data["detections_after_gate"] / data["frames_processed"], 2),
        data["detections_per_processed_frame"],
    )
    check("no more tracks written than created", data["tracks_written"] <= data["tracks_created"], True)
    check(
        "tracks covering half the clip are among the written ones",
        data["tracks_covering_half_the_clip"] <= data["tracks_written"],
        True,
    )
    check(
        "real-time factor follows from the stride",
        round(data["fps_wall"] / data["effective_fps"], 2),
        0.64,
    )
    check(
        "the longest track cannot outrun the clip",
        max(data["track_length_top10"].values()) <= data["frames_processed"],
        True,
    )

    # 3. Each of those numbers is written in the README, so prose and file cannot drift.
    for literal in ("254 of 508", "26.65 s", "9.53", "0.64x real time", "11.54",
                    "3,818", "6,596", "1,165", "56", "19.06", "24", "250 of 254"):
        check(f"README states {literal}", literal in readme, True)

    # 4. The camera shift the README quotes is the one the run measured.
    check("camera shift per frame", data["camera_shift_px_per_frame_mean"], [1.39, 1.67])
    check("README states the camera shift", "1.39 px in x, 1.67 px in y" in readme, True)

    # 5. The README keeps the limits that make the numbers readable.
    check("README says distances are pixels, not metres", "No pitch calibration, so no metres" in readme, True)
    check("README says it was not re-run", "One run, not a fresh re-run" in readme, True)

    print()
    if FAILS:
        print(f"{len(FAILS)} check(s) failed: {', '.join(FAILS)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
