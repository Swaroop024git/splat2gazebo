#!/usr/bin/env python3
"""
Stage 1: Extract sharp, evenly spaced frames from a room video (mp4/mov/mkv/avi/webm).

Uses PyAV (with OpenCV fallback) so no system ffmpeg binary is required.
Within each temporal window, selects the sharpest frame via Laplacian variance
to suppress handheld motion blur.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _sharpness(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _resize_max_side(bgr: np.ndarray, max_side: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    m = max(h, w)
    if max_side <= 0 or m <= max_side:
        return bgr
    scale = max_side / float(m)
    new_w = max(2, (int(round(w * scale)) // 2) * 2)
    new_h = max(2, (int(round(h * scale)) // 2) * 2)
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


_BT2020_TO_709 = np.array(
    [
        [1.6605, -0.5876, -0.0728],
        [-0.1246, 1.1329, -0.0083],
        [-0.0182, -0.1006, 1.1187],
    ],
    dtype=np.float32,
)


def _hlg_to_sdr_bgr(rgb16: np.ndarray) -> np.ndarray:
    """Fixed-exposure HLG (Apple Dolby Vision 10-bit) -> SDR sRGB BGR uint8 (no per-frame flicker)."""
    x = rgb16.astype(np.float32) * (1.0 / 65535.0)
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    lin = np.where(x <= 0.5, (x * x) * (1.0 / 3.0), (np.exp((x - c) * (1.0 / a)) + b) * (1.0 / 12.0))
    lin709 = np.clip(lin @ _BT2020_TO_709.T, 0.0, None) * 1.45
    # Soft fixed highlight rolloff so bright windows stay clean without dimming interiors
    tm = np.clip(lin709 / (1.0 + lin709 * 0.45), 0.0, 1.0)
    srgb = np.where(tm <= 0.0031308, 12.92 * tm, 1.055 * (tm ** (1.0 / 2.4)) - 0.055)
    rgb8 = (np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    return cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR)


def _iter_video_frames(video_path: Path):
    """Yields BGR uint8 frames, trying PyAV first (handles phone rotation + 10-bit HLG HDR)."""
    try:
        import av

        container = av.open(str(video_path))
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        rotation = 0
        if "rotate" in stream.metadata:
            try:
                rotation = int(stream.metadata["rotate"]) % 360
            except ValueError:
                rotation = 0
        is_hlg = (stream.codec_context.color_trc == 18) or (
            stream.codec_context.pix_fmt is not None and "10" in stream.codec_context.pix_fmt
            and stream.codec_context.color_primaries == 9
        )
        total = stream.frames or 0
        fps = float(stream.average_rate) if stream.average_rate else 30.0
        yield_info = {
            "backend": "pyav+hlg_tonemap" if is_hlg else "pyav",
            "total_hint": total,
            "fps": fps,
            "rotation": rotation,
            "hdr_tonemapped": bool(is_hlg),
        }

        def gen():
            for frame in container.decode(stream):
                arr = frame.to_ndarray(format="bgr24")
                if rotation == 90:
                    arr = cv2.rotate(arr, cv2.ROTATE_90_CLOCKWISE)
                elif rotation == 180:
                    arr = cv2.rotate(arr, cv2.ROTATE_180)
                elif rotation == 270:
                    arr = cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
                # Keep raw frame lazily so HLG tone-mapping runs only on winning sharp frames
                yield (arr, frame if is_hlg else None, rotation)
            container.close()

        return yield_info, gen()
    except Exception:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        yield_info = {"backend": "opencv", "total_hint": total, "fps": fps, "rotation": 0}

        def gen():
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame
            cap.release()

        return yield_info, gen()


def extract_frames(
    video_path: Path,
    out_dir: Path,
    target_frames: int = 80,
    max_side: int = 1024,
    jpg_quality: int = 95,
) -> dict:
    frames_dir = out_dir / "frames"
    if frames_dir.exists():
        for old in frames_dir.glob("*"):
            old.unlink()
    frames_dir.mkdir(parents=True, exist_ok=True)

    info, _ = _iter_video_frames(video_path)
    total_hint = info["total_hint"]

    # First pass if total count is unknown
    if total_hint <= 0:
        _, g = _iter_video_frames(video_path)
        total_hint = sum(1 for _ in g)
        if total_hint == 0:
            raise RuntimeError(f"Video has zero readable frames: {video_path}")

    n_windows = min(target_frames, total_hint)
    window_size = max(1, total_hint / float(n_windows))
    print(
        f"[01_extract] {video_path.name} | backend={info['backend']} | "
        f"frames={total_hint} | fps={info['fps']:.1f} | selecting={n_windows} sharp frames"
    )

    _, gen = _iter_video_frames(video_path)
    saved = []
    cur_win = 0
    best_frame = None
    best_rgb16 = None
    best_rot = 0
    best_score = -1.0
    best_idx = 0

    def flush_window(win_idx: int):
        nonlocal best_frame, best_rgb16, best_rot, best_score, best_idx
        if best_frame is None:
            return
        out_img = best_frame
        if best_rgb16 is not None:
            arr = _hlg_to_sdr_bgr(best_rgb16)
            if best_rot == 90:
                arr = cv2.rotate(arr, cv2.ROTATE_90_CLOCKWISE)
            elif best_rot == 180:
                arr = cv2.rotate(arr, cv2.ROTATE_180)
            elif best_rot == 270:
                arr = cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
            out_img = _resize_max_side(arr, max_side)
        name = f"frame_{win_idx:04d}.jpg"
        cv2.imwrite(str(frames_dir / name), out_img, [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
        saved.append({"file": name, "src_index": int(best_idx), "sharpness": round(best_score, 2)})
        best_frame = None
        best_rgb16 = None
        best_score = -1.0

    for idx, item in enumerate(gen):
        if isinstance(item, tuple):
            frame, raw_av, rot = item
        else:
            frame, raw_av, rot = item, None, 0
        win = min(n_windows - 1, int(idx / window_size))
        if win != cur_win:
            flush_window(cur_win)
            cur_win = win
        resized = _resize_max_side(frame, max_side)
        score = _sharpness(resized)
        if score > best_score:
            best_score = score
            best_frame = resized
            best_rgb16 = raw_av.to_ndarray(format="rgb48le") if raw_av is not None else None
            best_rot = rot
            best_idx = idx
    flush_window(cur_win)

    h, w = cv2.imread(str(frames_dir / saved[0]["file"])).shape[:2]
    meta = {
        "video": str(video_path),
        "backend": info["backend"],
        "source_frames": total_hint,
        "source_fps": info["fps"],
        "rotation_applied": info["rotation"],
        "extracted_count": len(saved),
        "width": int(w),
        "height": int(h),
        "frames": saved,
    }
    (out_dir / "frame_stats.json").write_text(json.dumps(meta, indent=2))
    avg_sharp = float(np.mean([s["sharpness"] for s in saved]))
    print(f"[01_extract] Saved {len(saved)} frames ({w}x{h}), mean sharpness={avg_sharp:.1f} -> {frames_dir}")
    return meta


def main():
    ap = argparse.ArgumentParser(description="Extract sharp frames from a room video.")
    ap.add_argument("--video", type=Path, required=True, help="Path to input video file.")
    ap.add_argument("--out", type=Path, required=True, help="Output run directory.")
    ap.add_argument("--target-frames", type=int, default=80, help="Number of sharp frames to keep.")
    ap.add_argument("--max-size", type=int, default=1024, help="Max image side in pixels.")
    args = ap.parse_args()
    extract_frames(args.video.resolve(), args.out.resolve(), args.target_frames, args.max_size)


if __name__ == "__main__":
    main()
