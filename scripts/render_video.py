import os
import sys
from typing import Optional

# Make project importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Reuse helpers and renderer from the main script
from make_full_video import (  # type: ignore
    build_video,
    prompt_with_default,
    prompt_int_with_default,
    list_files_with_ext,
    list_subdirs,
    choose_from_list,
    parse_color,
)


def prompt_audio(project_dir_default: Optional[str] = None) -> tuple[str, Optional[str]]:
    """Ask for a project folder (to auto-pick story.wav) or a direct audio file.

    Returns (audio_path, project_dir)
    """
    use_project = prompt_with_default("Use an existing project folder? (y/n)", "y").lower() == "y"
    if use_project:
        base = os.path.join(PROJECT_ROOT, "final")
        os.makedirs(base, exist_ok=True)
        projects = [os.path.join(base, d) for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
        if not projects:
            print("No projects in 'final/'. Switching to manual audio selection…")
        else:
            projects.sort()
            if project_dir_default and os.path.isdir(project_dir_default):
                try:
                    idx = projects.index(project_dir_default)
                    print(f"Default project: {os.path.basename(project_dir_default)} (index {idx+1})")
                except ValueError:
                    pass
            proj = choose_from_list("Select project folder:", projects)
            audio = os.path.join(proj, "story.wav")
            if not os.path.isfile(audio):
                raise SystemExit(f"Audio not found: {audio}")
            return audio, proj

    # Manual audio selection
    default_audio = os.path.join(PROJECT_ROOT, "assets", "audio", "story_draft.wav")
    audio_path = prompt_with_default("Path to WAV/MP3 audio", default_audio).strip().strip('"')
    if not os.path.isfile(audio_path):
        raise SystemExit(f"Audio not found: {audio_path}")
    return audio_path, None


def prompt_background_dir() -> str:
    videos_root = os.path.join(PROJECT_ROOT, "assets", "videos")
    subdirs = list_subdirs(videos_root)
    if not subdirs:
        raise SystemExit(f"No background video folders found in '{videos_root}'.")
    return choose_from_list("Select background video folder:", subdirs)


def prompt_effect_file() -> str:
    effects_dir = os.path.join(PROJECT_ROOT, "assets", "effects")
    effects = list_files_with_ext(effects_dir, (".mp4", ".mov", ".avi"))
    if not effects:
        raise SystemExit(f"No effects found in '{effects_dir}'.")
    return choose_from_list("Select overlay effect:", effects)


def prompt_font_file() -> str:
    fonts_dir = os.path.join(PROJECT_ROOT, "assets", "fonts")
    fonts = list_files_with_ext(fonts_dir, (".ttf", ".otf"))
    if not fonts:
        raise SystemExit(f"No fonts found in '{fonts_dir}'.")
    return choose_from_list("Select subtitle font:", fonts)


def main() -> int:
    print("=== Render Video (reuse existing audio) ===")

    audio_path, project_dir = prompt_audio()
    background_dir = prompt_background_dir()
    effect_path = prompt_effect_file()
    font_path = prompt_font_file()

    default_color = "#8000E4"
    color_input = prompt_with_default("Subtitle highlight color (name/#RRGGBB/R,G,B)", default_color)
    try:
        hl_color = parse_color(color_input)
    except Exception:
        hl_color = parse_color(default_color)

    # Subtitle mode
    sub_mode = prompt_with_default("Subtitle mode (ass/animated)", "animated").strip().lower()
    if sub_mode not in ("ass", "animated"):
        sub_mode = "animated"

    # Output
    if project_dir:
        output_path = os.path.join(project_dir, "video.mp4")
    else:
        out_dir = os.path.join(PROJECT_ROOT, "final")
        os.makedirs(out_dir, exist_ok=True)
        output_path = os.path.join(out_dir, "render_test.mp4")

    print("Building video…")
    build_video(
        audio_path=audio_path,
        background_dir=background_dir,
        effect_path=effect_path,
        font_path=font_path,
        highlight_color=hl_color,
        output_path=output_path,
        max_duration_sec=None,
        subtitle_mode=sub_mode,
        project_dir=project_dir,
    )
    print(f"Saved video → {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


