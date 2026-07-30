#!/usr/bin/env python3
"""Download Kokoro weights into ./models so they ship inside the bundle.

Run at build time. Bundling matters: without it the first request on every new
instance pays a ~350 MB download before it can answer, which on a cold
serverless start is the difference between "slow" and "timed out".

    python scripts/fetch_models.py                 # default voices
    python scripts/fetch_models.py --all-voices    # all 55 (+28 MB)
    python scripts/fetch_models.py --voices af_heart,am_puck

Weight choice is deliberate - see expressive_tts/engine.py for the benchmark.
fp32 is both the fastest and the smallest-latency option here; the int8 export
runs *slower* than realtime on CPU.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO = "onnx-community/Kokoro-82M-v1.0-ONNX"

# Voices worth having resident by default: the highest-graded English packs.
DEFAULT_VOICES = (
    "af_heart", "af_bella", "af_nicole", "af_aoede", "af_kore", "af_sarah",
    "am_puck", "am_fenrir", "am_michael", "am_onyx",
    "bf_emma", "bm_george", "bm_fable",
)

ALL_VOICES = (
    "af_alloy af_aoede af_bella af_heart af_jessica af_kore af_nicole af_nova "
    "af_river af_sarah af_sky am_adam am_echo am_eric am_fenrir am_liam "
    "am_michael am_onyx am_puck am_santa bf_alice bf_emma bf_isabella bf_lily "
    "bm_daniel bm_fable bm_george bm_lewis ef_dora em_alex em_santa ff_siwis "
    "hf_alpha hf_beta hm_omega hm_psi if_sara im_nicola jf_alpha "
    "jf_gongitsune jf_nezumi jf_tebukuro jm_kumo pf_dora pm_alex pm_santa "
    "zf_xiaobei zf_xiaoni zf_xiaoxiao zf_xiaoyi zm_yunjian zm_yunxi "
    "zm_yunxia zm_yunyang"
).split()


def fetch(repo: str, filename: str, dest_root: Path) -> Path:
    from huggingface_hub import hf_hub_download

    dest = dest_root / filename
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  = {filename} ({dest.stat().st_size / 1e6:.1f} MB, cached)")
        return dest

    src = hf_hub_download(repo, filename)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Copy rather than symlink: the HF cache is not part of the bundle.
    shutil.copyfile(src, dest)
    print(f"  + {filename} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--variant", default="model",
                        help="model | model_fp16 | model_quantized (fp32 recommended)")
    parser.add_argument("--out", default=str(REPO_ROOT / "models"))
    parser.add_argument("--voices", default="",
                        help="comma-separated voice ids")
    parser.add_argument("--all-voices", action="store_true")
    args = parser.parse_args()

    dest_root = Path(args.out)
    if args.all_voices:
        wanted = ALL_VOICES
    elif args.voices:
        wanted = [v.strip() for v in args.voices.split(",") if v.strip()]
    else:
        wanted = list(DEFAULT_VOICES)

    print(f"Fetching {args.repo} -> {dest_root}")
    fetch(args.repo, f"onnx/{args.variant}.onnx", dest_root)
    fetch(args.repo, "tokenizer.json", dest_root)
    fetch(args.repo, "config.json", dest_root)
    for voice in wanted:
        fetch(args.repo, f"voices/{voice}.bin", dest_root)

    total = sum(p.stat().st_size for p in dest_root.rglob("*") if p.is_file())
    print(f"\nBundled {total / 1e6:.1f} MB into {dest_root}")
    if args.variant != "model":
        print("note: fp32 ('model') benchmarks fastest on CPU; "
              "quantised exports are slower or unstable.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
