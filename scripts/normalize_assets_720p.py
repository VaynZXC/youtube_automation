import os
import sys
import subprocess


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def convert_video_720p(src: str, dst: str) -> None:
    ensure_dir(os.path.dirname(dst))
    # Cover-scale to 1280x720 without bars, exact crop to eliminate rounding artifacts
    # Re-encode with good speed-quality tradeoff
    cmd = [
        "ffmpeg", "-y",
        "-i", src,
        "-filter:v",
        "fps=30,scale=1280:720:flags=lanczos:force_original_aspect_ratio=increase,setsar=1,crop=1280:720:exact=1",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k",
        dst,
    ]
    subprocess.run(cmd, check=True)


def walk_and_convert(src_root: str, dst_root: str, video_exts=(".mp4", ".mov", ".avi", ".mkv")) -> None:
    for dirpath, _, filenames in os.walk(src_root):
        for name in filenames:
            if not name.lower().endswith(video_exts):
                continue
            src = os.path.join(dirpath, name)
            rel = os.path.relpath(src, src_root)
            dst = os.path.join(dst_root, rel)
            # change extension to mp4 for consistency
            dst = os.path.splitext(dst)[0] + ".mp4"
            if os.path.isfile(dst):
                print(f"Skip (exists): {dst}")
                continue
            print(f"Convert → {dst}")
            convert_video_720p(src, dst)


def main() -> int:
    # Normalize effects
    effects_src = os.path.join(PROJECT_ROOT, "assets", "effects")
    effects_dst = os.path.join(PROJECT_ROOT, "assets", "effects_720p")
    ensure_dir(effects_dst)
    if os.path.isdir(effects_src):
        walk_and_convert(effects_src, effects_dst)

    # Normalize background videos
    videos_src = os.path.join(PROJECT_ROOT, "assets", "videos")
    videos_dst = os.path.join(PROJECT_ROOT, "assets", "videos_720p")
    ensure_dir(videos_dst)
    if os.path.isdir(videos_src):
        # keep subfolder structure (e.g., walking/…)
        walk_and_convert(videos_src, videos_dst)

    print("Done. Use *_720p folders for rendering without quality loss from repeated scaling.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


