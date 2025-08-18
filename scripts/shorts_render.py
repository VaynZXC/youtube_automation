import os
import sys
import argparse
import subprocess

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
for p in (PROJECT_ROOT, SRC_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from make_full_video import parse_color  # type: ignore
from ytstory.status import read_info  # type: ignore


def render_vertical(
    audio_path: str,
    background_path: str,
    effect_path: str,
    ass_path: str | None,
    output_path: str,
    duration_sec: float | None,
    mirror_bg: bool,
    mirror_eff: bool,
    zoom_bg: float,
    zoom_eff: float,
    quiet: bool,
) -> None:
    width, height = 1080, 1920
    eff = effect_path.replace("\\", "/")
    bg = background_path.replace("\\", "/")

    vcodec = "h264_nvenc"
    preset = "p1"
    rate_flag = "-cq"
    rate_val = "23"

    # Build GPU and CPU filter chains (fallback if GPU fails handled by try/except)
    zb = max(1.0, float(zoom_bg))
    ze = max(1.0, float(zoom_eff))
    zwb_w, zwb_h = int(width * zb), int(height * zb)
    zwe_w, zwe_h = int(width * ze), int(height * ze)

    def _ops_gpu(w: int, h: int, mirror: bool) -> str:
        core = f"format=nv12,hwupload_cuda,scale_cuda={w}:{h}:interp_algo=lanczos:force_original_aspect_ratio=increase,setsar=1,crop={width}:{height}:exact=1"
        if mirror:
            core = "hflip," + core
        return core + ",hwdownload,format=nv12"

    def _ops_cpu(w: int, h: int, mirror: bool) -> str:
        core = f"scale={w}:{h}:flags=lanczos:force_original_aspect_ratio=increase,setsar=1,crop={width}:{height}:exact=1,format=yuv420p"
        if mirror:
            core = "hflip," + core
        return core

    bg_gpu = _ops_gpu(zwb_w, zwb_h, mirror_bg)
    eff_gpu = _ops_gpu(zwe_w, zwe_h, mirror_eff) + ",lutyuv=y='if(lt(val,50),0,val)'"
    bg_cpu = _ops_cpu(zwb_w, zwb_h, mirror_bg)
    eff_cpu = _ops_cpu(zwe_w, zwe_h, mirror_eff) + ",lutyuv=y='if(lt(val,50),0,val)'"

    def _one_pass(use_gpu: bool) -> None:
        flt = (
            f"[1:v]{bg_gpu if use_gpu else bg_cpu}[bg];"
            f"[0:v]{eff_gpu if use_gpu else eff_cpu}[eff];"
            + ("[bg][eff]blend=all_mode=lighten:all_opacity=%s:shortest=1,fade=t=in:st=0:d=2" if not ass_path else f"[bg][eff]blend=all_mode=lighten:all_opacity=%s:shortest=1,subtitles={ass_path.replace('\\','/')}:fontsdir=assets/fonts,fade=t=in:st=0:d=2")
            + "[v]"
        )
        cmd = [
            "ffmpeg", "-y",
        ]
        if quiet:
            cmd += ["-v", "error", "-hide_banner"]
        # Read per-project opacity from info (if rendering from a project folder path)
        opacity = None
        try:
            proj_dir = os.path.dirname(output_path)
            info_path = os.path.join(proj_dir, "info.txt")
            if os.path.isfile(info_path):
                meta = read_info(proj_dir)
                raw = (meta.get("fx_effect_opacity") or meta.get("effect_opacity") or "").strip()
                if raw:
                    try:
                        opacity = float(raw)
                    except Exception:
                        opacity = None
        except Exception:
            opacity = None
        if opacity is None:
            opacity = 0.3
        try:
            opacity = max(0.0, min(1.0, float(opacity)))
        except Exception:
            opacity = 0.3

        cmd += [
            "-stream_loop", "-1", "-i", eff,
            "-stream_loop", "-1", "-i", bg,
            "-i", audio_path,
            "-filter_complex", (flt % (f"{opacity:.3f}",)),
            "-map", "[v]", "-map", "2:a",
            "-c:v", vcodec, "-preset", preset, rate_flag, rate_val,
            "-rc-lookahead", "20", "-spatial_aq", "1", "-temporal_aq", "1", "-aq-strength", "8",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-shortest", "-movflags", "+faststart",
        ]
        if duration_sec is not None:
            cmd += ["-t", f"{float(duration_sec):.3f}"]
        cmd += [output_path]
        subprocess.run(cmd, check=True)

    try:
        _one_pass(True)
    except Exception:
        try:
            _one_pass(False)
        except Exception as e:
            raise SystemExit(f"ffmpeg vertical compose failed: {e}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Render vertical (1080x1920) short video from assets and audio")
    ap.add_argument("--project", required=True, help="Path to project folder (contains story.wav and info.txt)")
    ap.add_argument("--effect", default=os.path.join(PROJECT_ROOT, "assets", "effects", "vintage.mp4"))
    ap.add_argument("--background", default=os.path.join(PROJECT_ROOT, "assets", "videos", "walking", "1", "1.mp4"))
    ap.add_argument("--ass", default=None, help="Optional ASS subtitle file path")
    ap.add_argument("--out", default=None, help="Output mp4 path (defaults to <project>/shorts.mp4)")
    ap.add_argument("--duration", type=float, default=60.0, help="Clamp duration (s)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    proj = os.path.abspath(args.project)
    audio = os.path.join(proj, "story.wav")
    if not os.path.isfile(audio):
        raise SystemExit(f"Audio not found: {audio}")

    meta = read_info(proj)
    # Read FX settings from project (with defaults)
    def _parse_bool(v):
        return str(v).strip().lower() in ("1", "true", "yes", "y")
    def _parse_float(v, dv):
        try:
            return float(v)
        except Exception:
            return dv

    mirror_bg = _parse_bool(meta.get("fx_mirror_bg"))
    mirror_eff = _parse_bool(meta.get("fx_mirror_eff"))
    zoom_bg = _parse_float(meta.get("fx_zoom_bg"), 1.0)
    zoom_eff = _parse_float(meta.get("fx_zoom_eff"), 1.0)

    out_path = args.out or os.path.join(proj, "shorts.mp4")
    render_vertical(
        audio_path=audio,
        background_path=args.background,
        effect_path=args.effect,
        ass_path=args.ass,
        output_path=out_path,
        duration_sec=args.duration,
        mirror_bg=mirror_bg,
        mirror_eff=mirror_eff,
        zoom_bg=zoom_bg,
        zoom_eff=zoom_eff,
        quiet=args.quiet,
    )
    print(f"[shorts-render] done: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


