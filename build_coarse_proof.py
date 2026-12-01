#!/usr/bin/env python3
"""Make a quick brightness-sorted proof before processing a whole movie."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def run(command: list[str]) -> None:
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def brightness(path: Path) -> float:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    luma = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    return float(luma.mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", type=Path, required=True)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--output", type=Path, default=Path("brightness-sort-proof.mp4"))
    parser.add_argument("--sample-fps", type=float, default=1.0)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--output-fps", type=int, default=60)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = parser.parse_args()

    if not args.ffmpeg:
        raise SystemExit("FFmpeg was not found. Install it or pass --ffmpeg /path/to/ffmpeg")
    if not args.movie.exists():
        raise SystemExit(f"Movie not found: {args.movie}")
    if args.audio and not args.audio.exists():
        raise SystemExit(f"Audio not found: {args.audio}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame_count = round(args.seconds * args.output_fps)

    with tempfile.TemporaryDirectory(prefix="brightness-proof-") as temp_name:
        temp = Path(temp_name)
        frames_dir = temp / "sampled"
        ordered_dir = temp / "ordered"
        frames_dir.mkdir()
        ordered_dir.mkdir()

        run(
            [
                args.ffmpeg,
                "-hide_banner",
                "-y",
                "-i",
                str(args.movie),
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                f"fps={args.sample_fps},scale={args.width}:-2:flags=area",
                "-q:v",
                "3",
                str(frames_dir / "%06d.jpg"),
            ]
        )

        frames = sorted(frames_dir.glob("*.jpg"))
        if not frames:
            raise SystemExit("FFmpeg produced no frames")

        scored = sorted(((frame, brightness(frame)) for frame in frames), key=lambda x: x[1])
        positions = np.linspace(0, len(scored) - 1, frame_count)
        selected = [scored[int(round(position))] for position in positions]

        for index, (source, _) in enumerate(selected, start=1):
            os.link(source, ordered_dir / f"{index:06d}.jpg")

        command = [
            args.ffmpeg,
            "-hide_banner",
            "-y",
            "-framerate",
            str(args.output_fps),
            "-i",
            str(ordered_dir / "%06d.jpg"),
        ]
        if args.audio:
            command += ["-i", str(args.audio), "-map", "0:v:0", "-map", "1:a:0"]
        command += [
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
        ]
        if args.audio:
            command += ["-c:a", "aac", "-b:a", "192k"]
        command += [
            "-t",
            f"{args.seconds:.6f}",
            "-movflags",
            "+faststart",
            str(args.output),
        ]
        run(command)

    print(
        f"Built {args.output}\n"
        f"Sampled source frames: {len(frames):,}\n"
        f"Output frames: {frame_count:,}\n"
        f"Brightness: {selected[0][1]:.3f} -> {selected[-1][1]:.3f}"
    )


if __name__ == "__main__":
    main()
