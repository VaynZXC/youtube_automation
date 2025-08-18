import argparse
import asyncio
import os
import sys
from datetime import datetime

# Ensure project root and src on path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
for p in (PROJECT_ROOT, SRC_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from ytstory.pipeline import PipelineConfig, run_pipeline
from ytstory.tts import split_text_to_chunks  # keep import to ensure env prepared
from ytstory.hw import detect_profile, save_profile


def main() -> int:
    ap = argparse.ArgumentParser(description="Async pipeline: story -> TTS -> video")
    ap.add_argument("--topic", required=False, default="A life-changing secret revealed after years")
    ap.add_argument("--target_words", type=int, default=3800)
    ap.add_argument("--voice", dest="voice_path", required=False, default=os.path.join("assets", "audio", "voices", "female.wav"))
    ap.add_argument("--background", dest="background_dir", required=False, default=os.path.join("assets", "videos", "walking"))
    ap.add_argument("--effect", dest="effect_path", required=False, default=os.path.join("assets", "effects", "vintage.mp4"))
    ap.add_argument("--font", dest="font_path", required=False, default=os.path.join("assets", "fonts", "Impact.ttf"))
    ap.add_argument("--mode", dest="mode", choices=["default", "animated", "ass", "none"], default="animated")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()

    try:
        prof = detect_profile()
        save_profile(prof, os.path.join("final", "hardware_profile.json"))
    except Exception:
        pass

    cfg = PipelineConfig(
        topic=args.topic,
        target_words=(200 if args.test else args.target_words),
        voice_path=args.voice_path,
        background_dir=args.background_dir,
        effect_path=args.effect_path,
        font_path=args.font_path,
        subtitle_mode=args.mode,
        test_mode=args.test,
        max_duration_sec=(30.0 if args.test else None),
    )

    print("=== Async Video Pipeline ===")
    print(f"started: {datetime.now().isoformat(timespec='seconds')}")
    story_path, audio_path, video_path = asyncio.run(run_pipeline(cfg))
    # Optional: generate thumbnail via Leonardo if token provided
    leonardo_key = os.getenv("LEONARDO_API_KEY")
    if leonardo_key:
        try:
            import subprocess
            project_dir = os.path.dirname(story_path)
            cmd = [
                os.fspath(sys.executable),
                os.path.join(PROJECT_ROOT, "scripts", "make_thumbnail_leonardo.py"),
                "--project", project_dir,
                "--api-key", leonardo_key,
                "--width", "1280",
                "--height", "720",
                "--preset", "CINEMATIC",
            ]
            subprocess.run(cmd, check=True)
        except Exception:
            pass
    print("All done.")
    print(f"story: {story_path}")
    print(f"audio: {audio_path}")
    print(f"video: {video_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


