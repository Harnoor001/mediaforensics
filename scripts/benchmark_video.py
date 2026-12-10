"""Time the full video analysis (decode, faces, CLIP, probes, fusion) on real clips.

    python scripts/benchmark_video.py [clip.mp4 ...] [--seconds 30]

Without arguments it builds a 30 s 1280x720 30 fps H.264 test clip. Prints the
per-stage timings reported in ``VideoAnalysisResult.timings_ms``. Run it while
holding ``plugins.heavy_job_lock()`` on a shared machine.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from mediaforensics import plugins
from mediaforensics.video.analyzer import VideoAnalyzer
from mediaforensics.video.config import VideoSettings
from mediaforensics.video.transforms import synthetic_clip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("clips", nargs="*", type=Path)
    parser.add_argument("--seconds", type=float, default=30.0)
    args = parser.parse_args()
    with plugins.heavy_job_lock():
        t0 = time.perf_counter()
        analyzer = VideoAnalyzer.from_settings(VideoSettings.from_env())
        print(f"model load {time.perf_counter() - t0:.1f} s")
        inputs = [(p.name, p.read_bytes()) for p in args.clips] or [
            (
                f"synthetic {args.seconds:.0f}s 720p",
                synthetic_clip(seconds=args.seconds, fps=30, size=(1280, 720)),
            )
        ]
        analyzer.analyze(inputs[0][1], "warm-up")  # first call compiles kernels
        for name, data in inputs:
            r = analyzer.analyze(data, name).result
            print(
                json.dumps(
                    {
                        "clip": name,
                        "duration_s": r.file.duration_s,
                        "resolution": f"{r.file.width}x{r.file.height}",
                        "frames_analyzed": r.frames_analyzed,
                        "faces": len(r.faces),
                        "verdict": r.verdict.value,
                        "timings_ms": r.timings_ms,
                    }
                )
            )


if __name__ == "__main__":
    main()
