import os
import sys
import time
import argparse


def _find_project_root(start_dir: str) -> str:
    cur = os.path.abspath(start_dir)
    for _ in range(6):
        if os.path.isdir(os.path.join(cur, "src", "ytstory")) or os.path.isdir(os.path.join(cur, "assets")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return os.path.abspath(start_dir)


PROJECT_ROOT = _find_project_root(os.path.dirname(__file__))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
for p in (PROJECT_ROOT, SRC_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from make_full_video import build_video, parse_color  # type: ignore
from ytstory.status import get_stage, set_stage, read_info  # type: ignore


def list_projects(base_dir: str) -> list[str]:
    if not os.path.isdir(base_dir):
        return []
    dirs = [os.path.join(base_dir, d) for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    def _mtime(p: str) -> float:
        try:
            wav = os.path.join(p, "story.wav")
            stxt = os.path.join(p, "story.txt")
            if os.path.isfile(wav):
                return os.path.getmtime(wav)
            if os.path.isfile(stxt):
                return os.path.getmtime(stxt)
            return os.path.getmtime(p)
        except Exception:
            return 0.0
    return sorted(dirs, key=_mtime, reverse=True)


def needs_render(project_dir: str) -> bool:
    audio_path = os.path.join(project_dir, "story.wav")
    video_out = os.path.join(project_dir, "video.mp4")
    if not os.path.isfile(audio_path):
        return False
    stage = get_stage(project_dir, "render")
    if stage in ("processing", "complete"):
        return False
    return not os.path.isfile(video_out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Queue worker: Render (root-level)")
    ap.add_argument("--base", default=os.path.join(PROJECT_ROOT, "final"))
    ap.add_argument("--background", default=os.path.join(PROJECT_ROOT, "assets", "videos", "walking"))
    ap.add_argument("--effect", default=os.path.join(PROJECT_ROOT, "assets", "effects", "vintage.mp4"))
    ap.add_argument("--font", default=os.path.join(PROJECT_ROOT, "assets", "fonts", "Impact.ttf"))
    ap.add_argument("--mode", default="animated", choices=["default", "animated", "ass", "none"])
    ap.add_argument("--color", default="#8000E4")
    ap.add_argument("--poll", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_duration", type=float, default=None)
    ap.add_argument("--quiet", action="store_true", help="Hide ffmpeg/misc logs; show only header and progress bar")
    args = ap.parse_args()
    # Detect TTS activity lock to decide filters path
    tts_lock = os.path.join(PROJECT_ROOT, "final", "_tts_active.lock")

    processed = 0
    hl = parse_color(args.color)

    while args.limit is None or processed < args.limit:
        found_any = False
        for proj in list_projects(args.base):
            if needs_render(proj):
                found_any = True
                audio_path = os.path.join(proj, "story.wav")
                video_out = os.path.join(proj, "video.mp4")
                # header block
                proj_name = os.path.basename(proj)
                meta = read_info(proj)
                bg_cfg = meta.get("background") or args.background
                eff_cfg = meta.get("effect") or args.effect
                font_cfg = meta.get("font") or args.font
                color_cfg = meta.get("effect_color") or args.color
                voice_cfg = meta.get("voice file") or meta.get("voice") or os.path.basename(audio_path)

                print(f"{proj_name} Video\nФон: {os.path.basename(bg_cfg)}\nЭффект: {os.path.basename(eff_cfg)}\nОзвучка: {os.path.basename(voice_cfg)}\nСубтитры: {args.mode}\nЦвет субтитров: {color_cfg}")
                # mark processing
                try:
                    set_stage(proj, "render", "processing")
                except Exception:
                    pass
                # FX options
                def _parse_bool(v):
                    return str(v).strip().lower() in ("1", "true", "yes", "y")
                def _parse_float(v, dv):
                    try:
                        return float(v)
                    except Exception:
                        return dv
                m_mirror_bg = _parse_bool(meta.get("fx_mirror_bg"))
                m_mirror_eff = _parse_bool(meta.get("fx_mirror_eff"))
                m_zoom_bg = _parse_float(meta.get("fx_zoom_bg"), 1.0)
                m_zoom_eff = _parse_float(meta.get("fx_zoom_eff"), 1.0)
                prefer_cpu = True
                try:
                    # If TTS is not active, we can allow GPU filters to load SM kernels
                    prefer_cpu = os.path.isfile(tts_lock)
                except Exception:
                    prefer_cpu = True
                build_video(
                    audio_path=audio_path,
                    background_dir=bg_cfg,
                    effect_path=eff_cfg,
                    font_path=font_cfg,
                    highlight_color=parse_color(color_cfg) if isinstance(color_cfg, str) else hl,
                    output_path=video_out,
                    max_duration_sec=args.max_duration,
                    subtitle_mode=args.mode,
                    project_dir=proj,
                    quiet=args.quiet,
                    mirror_bg=m_mirror_bg,
                    mirror_eff=m_mirror_eff,
                    zoom_bg=m_zoom_bg,
                    zoom_eff=m_zoom_eff,
                    prefer_cpu_filters=prefer_cpu,
                )
                # mark completion
                try:
                    set_stage(proj, "render", "complete")
                except Exception:
                    pass
                print(f"[render-worker] done: {video_out}")
                processed += 1
                if args.limit is not None and processed >= args.limit:
                    break
        if not found_any:
            time.sleep(args.poll)

    print("[render-worker] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import os
import sys
import time
import argparse

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
for p in (PROJECT_ROOT, SRC_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from make_full_video import build_video  # type: ignore


def list_projects(base_dir: str) -> list[str]:
    if not os.path.isdir(base_dir):
        return []
    return [os.path.join(base_dir, d) for d in sorted(os.listdir(base_dir)) if os.path.isdir(os.path.join(base_dir, d))]


def needs_render(project_dir: str) -> bool:
    audio_path = os.path.join(project_dir, "story.wav")
    video_out = os.path.join(project_dir, "video.mp4")
    return os.path.isfile(audio_path) and (not os.path.isfile(video_out))


def main() -> int:
    ap = argparse.ArgumentParser(description="Queue worker: render video for projects with story.wav")
    ap.add_argument("--base", default=os.path.join("final"))
    ap.add_argument("--background", default=os.path.join("assets", "videos", "walking"))
    ap.add_argument("--effect", default=os.path.join("assets", "effects", "vintage.mp4"))
    ap.add_argument("--font", default=os.path.join("assets", "fonts", "Impact.ttf"))
    ap.add_argument("--mode", default="animated", choices=["default", "animated", "ass", "none"])
    ap.add_argument("--color", default="#8000E4")
    ap.add_argument("--poll", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_duration", type=float, default=None, help="Clamp duration (e.g., 30.0 for tests)")
    args = ap.parse_args()

    processed = 0
    from make_full_video import parse_color  # type: ignore
    hl = parse_color(args.color)

    while args.limit is None or processed < args.limit:
        found_any = False
        for proj in list_projects(args.base):
            if needs_render(proj):
                found_any = True
                audio_path = os.path.join(proj, "story.wav")
                video_out = os.path.join(proj, "video.mp4")
                print(f"[render-worker] {proj} -> video.mp4")
                build_video(
                    audio_path=audio_path,
                    background_dir=args.background,
                    effect_path=args.effect,
                    font_path=args.font,
                    highlight_color=hl,
                    output_path=video_out,
                    max_duration_sec=args.max_duration,
                    subtitle_mode=args.mode,
                    project_dir=proj,
                )
                print(f"[render-worker] done: {video_out}")
                processed += 1
                if args.limit is not None and processed >= args.limit:
                    break
        if not found_any:
            time.sleep(args.poll)

    print("[render-worker] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


