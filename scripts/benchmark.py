#!/usr/bin/env python3
"""Measure latency and realtime factor on the current machine.

    python scripts/benchmark.py
    python scripts/benchmark.py --voice am_puck --runs 5 --samples out/

Numbers that matter for live conversation:

``TTFA``  time to first audio - how long the caller waits before hearing
          anything. Dominated by the length of the first chunk.
``RTF``   generate seconds per audio second. Must stay below 1.0 or playback
          outruns generation; below ~0.5 leaves headroom for a busy instance.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from expressive_tts.config import SAMPLE_RATE  # noqa: E402
from expressive_tts.engine import engine  # noqa: E402
from expressive_tts.pipeline import SynthesisOptions, shared_pipeline  # noqa: E402

CASES = [
    ("short reply", "Sure, I can help with that."),
    ("medium turn", "I've been thinking about what you said yesterday, and "
                    "honestly I think you were right from the beginning."),
    ("long turn", "There are three things worth checking first. The model "
                  "itself is small enough to run on a couple of cores, which "
                  "is the whole point. The front-end is where most of the "
                  "quality comes from. And the expressive layer is what makes "
                  "it sound like a person rather than a reader."),
    ("expressive", "[breath] Okay, so - <excited>it actually worked!</excited> "
                   "[laugh] I did not expect that."),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--emotion", default="warm")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--samples", default="", help="directory to write WAVs to")
    args = parser.parse_args()

    pipeline = shared_pipeline()

    started = time.perf_counter()
    engine.load()
    print(f"engine load      {time.perf_counter() - started:6.2f} s  "
          f"({engine.info()['source']}, {engine.info()['threads']} threads)")

    started = time.perf_counter()
    pipeline.warm(args.voice)
    print(f"warm caches      {time.perf_counter() - started:6.2f} s\n")

    print(f"{'case':<14}{'TTFA':>9}{'audio':>9}{'wall':>9}{'RTF':>8}{'xRT':>7}")
    print("-" * 56)

    sample_dir = Path(args.samples) if args.samples else None
    if sample_dir:
        sample_dir.mkdir(parents=True, exist_ok=True)

    all_rtf = []
    for name, text in CASES:
        ttfa_runs, rtf_runs, audio_seconds, wall_runs = [], [], 0.0, []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            first = None
            total = 0.0
            for segment in pipeline.stream(
                    text, SynthesisOptions(voice=args.voice, emotion=args.emotion)):
                if first is None:
                    first = time.perf_counter() - t0
                total += segment.duration
            wall = time.perf_counter() - t0
            ttfa_runs.append(first or 0.0)
            wall_runs.append(wall)
            rtf_runs.append(wall / max(total, 1e-6))
            audio_seconds = total

        ttfa = statistics.median(ttfa_runs)
        rtf = statistics.median(rtf_runs)
        wall = statistics.median(wall_runs)
        all_rtf.append(rtf)
        print(f"{name:<14}{ttfa * 1000:>7.0f}ms{audio_seconds:>8.2f}s"
              f"{wall * 1000:>7.0f}ms{rtf:>8.3f}{1 / rtf:>6.1f}x")

        if sample_dir:
            import wave

            import numpy as np
            audio, _ = pipeline.synthesize(
                text, SynthesisOptions(voice=args.voice, emotion=args.emotion))
            path = sample_dir / f"{name.replace(' ', '_')}.wav"
            with wave.open(str(path), "wb") as fh:
                fh.setnchannels(1)
                fh.setsampwidth(2)
                fh.setframerate(SAMPLE_RATE)
                fh.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())

    print("-" * 56)
    worst = max(all_rtf)
    print(f"worst RTF {worst:.3f} ({1 / worst:.1f}x realtime)")
    if worst >= 1.0:
        print("WARNING: slower than realtime; streaming playback will stall.")
        return 1
    if sample_dir:
        print(f"samples written to {sample_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
