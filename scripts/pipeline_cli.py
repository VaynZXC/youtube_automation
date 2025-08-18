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

    # Resolve assets robustly: pick real directories/files if defaults are placeholders
    def _has_videos(folder: str) -> bool:
        try:
            return os.path.isdir(folder) and any(name.lower().endswith((".mp4", ".mov", ".avi")) for name in os.listdir(folder))
        except Exception:
            return False

    def _pick_background_dir(pref: str) -> str:
        # 1) If folder has videos directly → use it
        if _has_videos(pref):
            return pref
        # 2) Try subfolders one level deep
        try:
            subs = [os.path.join(pref, d) for d in sorted(os.listdir(pref)) if os.path.isdir(os.path.join(pref, d))]
        except Exception:
            subs = []
        for d in subs:
            if _has_videos(d):
                return d
        # 3) Try assets/videos/walking subfolders
        root = os.path.join("assets", "videos", "walking")
        try:
            subs2 = [os.path.join(root, d) for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d))]
        except Exception:
            subs2 = []
        for d in subs2:
            if _has_videos(d):
                return d
        # 4) Fallback: any subdir under assets/videos
        root2 = os.path.join("assets", "videos")
        try:
            subs3 = [os.path.join(root2, d) for d in sorted(os.listdir(root2)) if os.path.isdir(os.path.join(root2, d))]
        except Exception:
            subs3 = []
        for d in subs3:
            if _has_videos(d):
                return d
        # 5) Return original (may raise later in builder)
        return pref

    def _pick_effect_file(pref: str) -> str:
        if os.path.isfile(pref):
            return pref
        root = os.path.join("assets", "effects")
        try:
            for name in sorted(os.listdir(root)):
                if name.lower().endswith((".mp4", ".mov", ".avi")):
                    return os.path.join(root, name)
        except Exception:
            pass
        return pref

    def _pick_font_file(pref: str) -> str:
        if os.path.isfile(pref):
            return pref
        root = os.path.join("assets", "fonts")
        try:
            for name in sorted(os.listdir(root)):
                if name.lower().endswith((".ttf", ".otf")):
                    return os.path.join(root, name)
        except Exception:
            pass
        return pref

    resolved_background = _pick_background_dir(args.background_dir)
    resolved_effect = _pick_effect_file(args.effect_path)
    resolved_font = _pick_font_file(args.font_path)

    cfg = PipelineConfig(
        topic=args.topic,
        target_words=(200 if args.test else args.target_words),
        voice_path=args.voice_path,
        background_dir=resolved_background,
        effect_path=resolved_effect,
        font_path=resolved_font,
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


