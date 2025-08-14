import os
import sys
import argparse


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from make_full_video import build_video  # type: ignore


def parse_color(color: str) -> tuple[int, int, int]:
    color = color.strip()
    if color.startswith("#") and len(color) == 7:
        r = int(color[1:3], 16)
        g = int(color[3:5], 16)
        b = int(color[5:7], 16)
        return (r, g, b)
    # simple r,g,b
    if "," in color:
        parts = [int(p.strip()) for p in color.split(",")]
        if len(parts) == 3:
            return (max(0, min(255, parts[0])), max(0, min(255, parts[1])), max(0, min(255, parts[2])))
    # default purple
    return (128, 0, 228)


def main() -> int:
    ap = argparse.ArgumentParser(description="Non-interactive video render")
    ap.add_argument("--audio", required=True, help="Path to story audio (wav/mp3)")
    ap.add_argument("--background", required=True, help="Background videos directory")
    ap.add_argument("--effect", required=True, help="Overlay effect file (mp4)")
    ap.add_argument("--font", required=True, help="Font file for subtitles (ttf/otf)")
    ap.add_argument("--color", default="#8000E4", help="Subtitle highlight color (#RRGGBB or R,G,B)")
    ap.add_argument("--mode", default="animated", choices=["animated", "ass", "none"], help="Subtitle mode")
    ap.add_argument("--output", required=True, help="Output video path")
    ap.add_argument("--max_duration", type=float, default=None, help="Render only first N seconds (test)")
    ap.add_argument("--project_dir", default=None, help="Project directory (for temp/ASS)")
    args = ap.parse_args()

    highlight_rgb = parse_color(args.color)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    build_video(
        audio_path=args.audio,
        background_dir=args.background,
        effect_path=args.effect,
        font_path=args.font,
        highlight_color=highlight_rgb,
        output_path=args.output,
        max_duration_sec=args.max_duration,
        subtitle_mode=args.mode,
        project_dir=args.project_dir,
    )
    # Avoid non-ASCII arrows for Windows consoles
    print(f"Saved video -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


