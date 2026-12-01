#!/usr/bin/env python3
"""Analyze a movie's frames and render them from darkest to brightest."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np


def run(command: list[str]) -> None:
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def probe(ffprobe: str, path: Path) -> dict:
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def video_fps(info: dict) -> float:
    video = next(stream for stream in info["streams"] if stream.get("codec_type") == "video")
    value = video.get("avg_frame_rate") or video.get("r_frame_rate")
    return float(Fraction(value))


def media_duration(info: dict) -> float:
    return float(info["format"]["duration"])


def analyze_every_frame(
    movie: Path,
    ffmpeg: str,
    work_dir: Path,
    width: int,
    height: int,
    source_fps: float,
    source_end: float | None,
    force: bool,
) -> np.ndarray:
    work_dir.mkdir(parents=True, exist_ok=True)
    cache = work_dir / "luminance.npz"
    csv_path = work_dir / "luminance.csv"
    movie_stat = movie.stat()

    if cache.exists() and not force:
        with np.load(cache) as saved:
            if (
                int(saved["movie_size"]) == movie_stat.st_size
                and int(saved["movie_mtime_ns"]) == movie_stat.st_mtime_ns
                and int(saved["width"]) == width
                and int(saved["height"]) == height
                and float(saved["source_end"]) == (source_end if source_end is not None else -1.0)
            ):
                values = saved["luma"]
                print(f"Reusing {len(values):,} saved frame scores from {cache}")
                return values

    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(movie)]
    if source_end is not None:
        command += ["-t", f"{source_end:.6f}"]
    command += [
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-vf",
        f"scale={width}:{height}:flags=area,format=rgb24",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "pipe:1",
    ]

    print("Scoring every frame with BT.709 weighted RGB brightness...", flush=True)
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    if process.stdout is None:
        raise RuntimeError("Could not open FFmpeg output")

    frame_bytes = width * height * 3
    chunks: list[np.ndarray] = []
    leftover = b""
    count = 0

    while True:
        data = process.stdout.read(frame_bytes * 256)
        if not data:
            break
        data = leftover + data
        complete = len(data) - len(data) % frame_bytes
        if complete:
            frames = np.frombuffer(data[:complete], dtype=np.uint8).reshape(-1, height, width, 3)
            luma = (
                frames[..., 0] * 0.2126
                + frames[..., 1] * 0.7152
                + frames[..., 2] * 0.0722
            ).mean(axis=(1, 2))
            chunks.append(luma.astype(np.float32))
            count += len(luma)
            if count // 10_000 != (count - len(luma)) // 10_000:
                print(f"  scored {count:,} frames", flush=True)
        leftover = data[complete:]

    return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)
    if leftover:
        raise RuntimeError("The decoded stream ended with a partial frame")
    if not chunks:
        raise RuntimeError("No frames were decoded")

    values = np.concatenate(chunks)
    np.savez_compressed(
        cache,
        luma=values,
        movie_size=np.array(movie_stat.st_size),
        movie_mtime_ns=np.array(movie_stat.st_mtime_ns),
        width=np.array(width),
        height=np.array(height),
        source_end=np.array(source_end if source_end is not None else -1.0),
    )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame_index", "source_time_seconds", "bt709_luma"])
        for index, value in enumerate(values):
            writer.writerow([index, f"{index / source_fps:.6f}", f"{value:.6f}"])
    return values


def choose_frames(
    luma: np.ndarray,
    duration: float,
    output_fps: int,
    hold_seconds: float,
    source_fps: float,
    work_dir: Path,
) -> np.ndarray:
    total = round(duration * output_fps)
    hold = min(round(hold_seconds * output_fps), total - 1)
    ramp_count = total - hold
    source_indices = np.arange(len(luma), dtype=np.int32)
    sorted_source = np.lexsort((source_indices, luma))
    positions = np.linspace(0, len(sorted_source) - 2, ramp_count)
    ramp = sorted_source[np.rint(positions).astype(np.int64)]
    selected = np.concatenate([ramp, np.full(hold, sorted_source[-1], dtype=np.int32)])

    with (work_dir / "selection.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["output_frame", "output_time", "source_frame", "source_time", "luma"])
        for output_index, source_index in enumerate(selected):
            writer.writerow(
                [
                    output_index,
                    f"{output_index / output_fps:.6f}",
                    int(source_index),
                    f"{source_index / source_fps:.6f}",
                    f"{luma[source_index]:.6f}",
                ]
            )
    print(f"Selected {len(selected):,} output frames from {len(luma):,} analyzed frames")
    return selected


def consecutive_ranges(values: np.ndarray) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    start = previous = int(values[0])
    for raw in values[1:]:
        value = int(raw)
        if value == previous + 1:
            previous = value
        else:
            ranges.append((start, previous))
            start = previous = value
    ranges.append((start, previous))
    return ranges


def select_expression(ranges: list[tuple[int, int]]) -> str:
    if not ranges:
        return "0"
    if len(ranges) == 1:
        start, end = ranges[0]
        return f"eq(n\\,{start})" if start == end else f"between(n\\,{start}\\,{end})"
    middle = len(ranges) // 2
    start, end = ranges[middle]
    left = select_expression(ranges[:middle])
    right = select_expression(ranges[middle + 1 :])
    return f"if(lt(n\\,{start})\\,{left}\\,if(lte(n\\,{end})\\,1\\,{right}))"


def extract_selected(
    movie: Path,
    ffmpeg: str,
    selected: np.ndarray,
    temp: Path,
    source_end: float | None,
) -> dict[int, Path]:
    unique = np.unique(selected)
    filter_file = temp / "select-filter.txt"
    filter_file.write_text(f"select={select_expression(consecutive_ranges(unique))}\n", encoding="utf-8")
    source_dir = temp / "selected-source-order"
    source_dir.mkdir()

    command = [ffmpeg, "-hide_banner", "-y", "-i", str(movie)]
    if source_end is not None:
        command += ["-t", f"{source_end:.6f}"]
    command += [
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-filter_script:v",
        str(filter_file),
        "-fps_mode",
        "passthrough",
        "-q:v",
        "3",
        str(source_dir / "%06d.jpg"),
    ]
    run(command)
    extracted = sorted(source_dir.glob("*.jpg"))
    if len(extracted) != len(unique):
        raise RuntimeError(f"Expected {len(unique):,} frames, extracted {len(extracted):,}")
    return dict(zip((int(value) for value in unique), extracted))


def atempo_filter(ratio: float) -> str:
    parts: list[float] = []
    while ratio > 2.0:
        parts.append(2.0)
        ratio /= 2.0
    while ratio < 0.5:
        parts.append(0.5)
        ratio /= 0.5
    parts.append(ratio)
    return ",".join(f"atempo={part:.9f}" for part in parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("brightness-sorted-final.mp4"))
    parser.add_argument("--duration", type=float, help="Output seconds; defaults to audio length")
    parser.add_argument("--source-end", type=float, help="Ignore source video after this many seconds")
    parser.add_argument("--output-fps", type=int, default=60)
    parser.add_argument("--brightest-hold", type=float, default=2.0)
    parser.add_argument("--analysis-width", type=int, default=64)
    parser.add_argument("--analysis-height", type=int, default=36)
    parser.add_argument("--work-dir", type=Path, default=Path("brightness-sort-analysis"))
    parser.add_argument("--force-analysis", action="store_true")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--ffprobe", default=shutil.which("ffprobe"))
    args = parser.parse_args()

    if not args.ffmpeg or not args.ffprobe:
        raise SystemExit("FFmpeg/ffprobe not found. Install FFmpeg or pass both executable paths.")
    for path in (args.movie, args.audio):
        if not path.exists():
            raise SystemExit(f"File not found: {path}")

    movie_info = probe(args.ffprobe, args.movie)
    audio_info = probe(args.ffprobe, args.audio)
    source_fps = video_fps(movie_info)
    audio_duration = media_duration(audio_info)
    duration = args.duration or audio_duration
    args.output.parent.mkdir(parents=True, exist_ok=True)

    luma = analyze_every_frame(
        args.movie,
        args.ffmpeg,
        args.work_dir,
        args.analysis_width,
        args.analysis_height,
        source_fps,
        args.source_end,
        args.force_analysis,
    )
    selected = choose_frames(
        luma,
        duration,
        args.output_fps,
        args.brightest_hold,
        source_fps,
        args.work_dir,
    )

    with tempfile.TemporaryDirectory(prefix="brightness-final-") as temp_name:
        temp = Path(temp_name)
        source_files = extract_selected(args.movie, args.ffmpeg, selected, temp, args.source_end)
        ordered = temp / "output-order"
        ordered.mkdir()
        for output_index, source_index in enumerate(selected, start=1):
            os.link(source_files[int(source_index)], ordered / f"{output_index:06d}.jpg")

        tempo = audio_duration / duration
        run(
            [
                args.ffmpeg,
                "-hide_banner",
                "-y",
                "-framerate",
                str(args.output_fps),
                "-i",
                str(ordered / "%06d.jpg"),
                "-i",
                str(args.audio),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-frames:v",
                str(len(selected)),
                "-af",
                f"{atempo_filter(tempo)},atrim=duration={duration:.9f},asetpts=N/SR/TB",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(args.output),
            ]
        )

    run([args.ffmpeg, "-v", "error", "-i", str(args.output), "-f", "null", "-"])
    print(f"Finished: {args.output}")


if __name__ == "__main__":
    main()
