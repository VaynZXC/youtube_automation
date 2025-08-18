import os
import math
import re
import sys
import time
from datetime import datetime
import argparse
import threading


def _start_spinner(message: str, interval_sec: float = 0.15):
    """Start a simple console spinner. Returns a (stop_event, thread)."""
    stop_event = threading.Event()

    def _run():
        frames = ["|", "/", "-", "\\"]
        idx = 0
        while not stop_event.is_set():
            try:
                print(f"\r{message} {frames[idx % len(frames)]}", end="", flush=True)
            except Exception:
                pass
            idx += 1
            stop_event.wait(interval_sec)
        # clear line
        try:
            print("\r" + " " * (len(message) + 4) + "\r", end="", flush=True)
        except Exception:
            pass

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    return stop_event, th
from typing import List, Optional, Tuple

# Ensure project root is on sys.path when the script is invoked from anywhere
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

# LLM story generation and local TTS helpers
from ytstory import story as story_gen  # type: ignore
from ytstory.hw import detect_profile, save_profile, recommend_settings  # type: ignore
from ytstory.tts import (  # type: ignore
    split_text_to_chunks,
    load_tts_model,
    synthesize_chunks,
    write_wav,
    synthesize_chunks_parallel,
)

# Video/subtitles deps
import numpy as np
import os as _os
import whisper  # type: ignore
from PIL import Image, ImageDraw, ImageFont
from moviepy.config import change_settings
import subprocess
from moviepy.video.io.VideoFileClip import VideoFileClip
from moviepy.audio.io.AudioFileClip import AudioFileClip
from moviepy.video.compositing.concatenate import concatenate_videoclips
from moviepy.video.VideoClip import TextClip, ColorClip, ImageClip
from moviepy.video.compositing.CompositeVideoClip import CompositeVideoClip
from moviepy.video.tools.subtitles import SubtitlesClip
from moviepy.video.fx.resize import resize


# Configure ImageMagick (same path as in scripts/video_maker.py)
change_settings({
    "IMAGEMAGICK_BINARY": r"C:\\Program Files\\ImageMagick-6.9.13-26-portable-Q16-x64\\convert.exe"
})


# Lazy Whisper model (load on first use, keep on CPU to avoid GPU contention with TTS)
_whisper_model = None


def _get_whisper_model(model_size: str = "small", device_preference: str = "auto"):
    global _whisper_model
    if _whisper_model is None:
        try:
            device = "cpu"
            if device_preference == "cuda":
                device = "cuda"
            elif device_preference == "auto":
                try:
                    import torch  # type: ignore
                    device = "cuda" if getattr(torch, "cuda", None) and torch.cuda.is_available() else "cpu"
                except Exception:
                    device = "cpu"
            _whisper_model = whisper.load_model(model_size, device=device)
        except TypeError:
            # Older whisper versions may not accept device kw; fall back to default (likely CPU-only build)
            _whisper_model = whisper.load_model(model_size)
    return _whisper_model


# ===== Utilities for prompts =====
def prompt_with_default(prompt_text: str, default_value: str) -> str:
    user_input = input(f"{prompt_text} [{default_value}]: ").strip()
    return user_input if user_input else default_value


def prompt_int_with_default(prompt_text: str, default_value: int, min_value: int, max_value: int) -> int:
    while True:
        user_input = input(f"{prompt_text} [{default_value}]: ").strip()
        if not user_input:
            return default_value
        try:
            num = int(user_input)
            num = max(min_value, min(max_value, num))
            return num
        except ValueError:
            print("Please enter an integer number.")


def prompt_float_with_default(prompt_text: str, default_value: float, min_value: float, max_value: float) -> float:
    while True:
        user_input = input(f"{prompt_text} [{default_value}]: ").strip()
        if not user_input:
            return default_value
        try:
            num = float(user_input)
            num = max(min_value, min(max_value, num))
            return num
        except ValueError:
            print("Please enter a number.")


def list_files_with_ext(folder: str, exts: Tuple[str, ...]) -> List[str]:
    if not os.path.isdir(folder):
        return []
    return [os.path.join(folder, name) for name in sorted(os.listdir(folder)) if name.lower().endswith(exts)]


def list_subdirs(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        return []
    return [os.path.join(folder, name) for name in sorted(os.listdir(folder)) if os.path.isdir(os.path.join(folder, name))]


def truncate_text_to_n_words_preserve_layout(text: str, max_words: int) -> str:
    """Return the text truncated to first max_words, preserving original layout.

    We count words by regex (\b\w+\b). When the limit is reached, we cut
    the original string at the end of that word, keeping punctuation and newlines
    intact up to that point.
    """
    if max_words <= 0:
        return ""
    word_iter = re.finditer(r"\b\w+\b", text)
    end_index = None
    count = 0
    for m in word_iter:
        count += 1
        end_index = m.end()
        if count >= max_words:
            break
    if end_index is None:
        return text
    truncated = text[:end_index].rstrip()
    if not truncated.endswith("\n"):
        truncated += "\n"
    return truncated


def choose_from_list(title: str, items: List[str]) -> str:
    if not items:
        raise RuntimeError(f"Nothing to choose for: {title}")
    print(title)
    for idx, path in enumerate(items, start=1):
        print(f"  {idx}. {os.path.basename(path)}")
    while True:
        user = input(f"Choose [1-{len(items)}]: ").strip()
        try:
            sel = int(user)
            if 1 <= sel <= len(items):
                return items[sel - 1]
        except ValueError:
            pass
        print("Invalid choice. Try again.")


def prompt_voice_file(voices_dir: str = os.path.join("assets", "audio", "voices")) -> str:
    voices = list_files_with_ext(voices_dir, (".wav", ".mp3", ".flac", ".m4a", ".ogg"))
    if not voices:
        print(f"No voice files found in '{voices_dir}'.")
        while True:
            path = input("Enter path to a reference voice file (wav/mp3): ").strip().strip('"')
            if os.path.isfile(path):
                return path
            print("File not found. Try again.")
    return choose_from_list("Select voice:", voices)


def prompt_background_dir(videos_root: str = os.path.join("assets", "videos")) -> str:
    subdirs = list_subdirs(videos_root)
    if not subdirs:
        raise SystemExit(f"No background video folders found in '{videos_root}'.")
    return choose_from_list("Select background video folder:", subdirs)


def prompt_effect_file(effects_dir: str = os.path.join("assets", "effects")) -> str:
    effects = list_files_with_ext(effects_dir, (".mp4", ".mov", ".avi"))
    if not effects:
        raise SystemExit(f"No effects found in '{effects_dir}'.")
    return choose_from_list("Select overlay effect:", effects)


def prompt_font_file(fonts_dir: str = os.path.join("assets", "fonts")) -> str:
    fonts = list_files_with_ext(fonts_dir, (".ttf", ".otf"))
    if not fonts:
        raise SystemExit(f"No fonts found in '{fonts_dir}'.")
    return choose_from_list("Select subtitle font:", fonts)


def parse_color(value: str) -> Tuple[int, int, int]:
    value = value.strip()
    named = {
        "purple": (128, 0, 228),
        "violet": (128, 0, 228),
        "white": (255, 255, 255),
        "black": (0, 0, 0),
        "red": (255, 0, 0),
        "green": (0, 255, 0),
        "blue": (0, 0, 255),
        "yellow": (255, 255, 0),
        "orange": (255, 165, 0),
        "cyan": (0, 255, 255),
        "magenta": (255, 0, 255),
    }
    if value.lower() in named:
        return named[value.lower()]
    m = re.fullmatch(r"#?([0-9a-fA-F]{6})", value)
    if m:
        hexv = m.group(1)
        return tuple(int(hexv[i:i+2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
    m2 = re.fullmatch(r"\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*", value)
    if m2:
        r, g, b = (int(m2.group(1)), int(m2.group(2)), int(m2.group(3)))
        return (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))
    raise ValueError("Unsupported color format. Use name, #RRGGBB or R,G,B")


# ===== Subtitle helpers (based on scripts/video_maker.py) =====
Image.ANTIALIAS = Image.LANCZOS  # type: ignore[attr-defined]
_font_cache: dict[Tuple[str, int, int], ImageFont.FreeTypeFont] = {}


def measure_word(word: str, font_path: str, size: int, stroke: int = 0) -> Tuple[int, int]:
    key = (font_path, size, stroke)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(font_path, size)
    font = _font_cache[key]
    bbox = font.getbbox(word, stroke_width=stroke)  # (x0,y0,x1,y1)
    w = bbox[2] - bbox[0] + stroke * 2
    h = bbox[3] - bbox[1] + stroke * 2
    return w, h


def generate_subtitles(audio_path: str, model_size: str = "small", device_preference: str = "auto"):
    # Allow overriding model size via env for performance (e.g., tiny/base)
    try:
        import os as _os_env
        env_size = (_os_env.getenv("YT_WHISPER_MODEL_SIZE") or "").strip()
        if env_size:
            model_size = env_size
        # By default keep word-level timestamps ON for accurate animated subtitles
        use_word_ts = (_os_env.getenv("YT_USE_WORD_TIMESTAMPS", "1").strip().lower() in ("1", "true", "yes", "y"))
    except Exception:
        use_word_ts = True
    model = _get_whisper_model(model_size=model_size, device_preference=device_preference)
    out, subs = model.transcribe(
        audio_path,
        word_timestamps=use_word_ts,
        condition_on_previous_text=False,
        temperature=0.0,
    ), []
    for seg in out["segments"]:
        s0, s1 = seg["start"], seg["end"]
        if s1 <= s0:
            continue

        if "words" in seg:
            words = [w["word"].strip().upper() for w in seg["words"] if w["word"].strip()]
            times = [(w["start"], w["end"]) for w in seg["words"] if w["word"].strip()]
        else:  # fallback: equal slices
            words = [w.upper() for w in re.findall(r"\b\w+\b|[.,!?;]", seg["text"])]
            if not words:
                continue
            step = (s1 - s0) / len(words)
            times = [(s0 + i * step, s0 + (i + 1) * step) for i in range(len(words))]

        base = times[0][0]
        rel = [(a - base, b - base) for a, b in times]

        for i in range(0, len(words), 5):
            chunk_w, chunk_t = words[i : i + 5], rel[i : i + 5]
            if not chunk_t:
                continue
            sub_s = s0 + chunk_t[0][0]
            sub_e = s0 + chunk_t[-1][1]
            rel_t = [(a - chunk_t[0][0], b - chunk_t[0][0]) for a, b in chunk_t]

            subs.append(
                ((sub_s, sub_e), (" ".join(chunk_w), tuple(chunk_w), tuple(rel_t), sub_s, sub_e))
            )
    return subs


def font_name_from_path(font_path: str) -> str:
    return os.path.splitext(os.path.basename(font_path))[0]


# ===== Simple segment subtitles (no animations) =====
def generate_segments_simple(
    audio_path: str,
    model_size: str = "small",
    device_preference: str = "auto",
) -> list[tuple[tuple[float, float], str]]:
    """Transcribe audio and return simple grouped subtitles without animations.

    - Groups text into ~5-word chunks per Whisper segment
    - Evenly distributes timings within the segment by word count
    Output: [((start, end), text), ...] for MoviePy SubtitlesClip with plain strings.
    """
    model = _get_whisper_model(model_size=model_size, device_preference=device_preference)
    out = model.transcribe(
        audio_path,
        word_timestamps=False,
        temperature=0.0,
        condition_on_previous_text=False,
    )
    segments = out.get("segments", [])
    subs: list[tuple[tuple[float, float], str]] = []
    for seg in segments:
        s0 = float(seg.get("start", 0.0))
        s1 = float(seg.get("end", s0 + 1.0))
        if s1 <= s0:
            continue
        raw = str(seg.get("text", "")).strip().replace("{", "(").replace("}", ")")
        if not raw:
            continue
        words = [w for w in raw.split() if w]
        total = len(words)
        if total == 0:
            continue
        dur = s1 - s0
        chunk_size = 5
        consumed = 0
        for i in range(0, total, chunk_size):
            chunk = words[i : i + chunk_size]
            if not chunk:
                continue
            start = s0 + dur * (consumed / total)
            consumed += len(chunk)
            end = s0 + dur * (consumed / total)
            txt = " ".join(chunk)
            subs.append(((start, end), txt))
    return subs


# ===== ASS subtitle helpers =====
def _ass_bgr_color(r: int, g: int, b: int, alpha: int = 0) -> str:
    """Return ASS color in &HAABBGGRR format (hex, little-endian BGR with alpha)."""
    a = max(0, min(255, alpha))
    r = max(0, min(255, r))
    g = max(0, min(255, g))
    b = max(0, min(255, b))
    return f"&H{a:02X}{b:02X}{g:02X}{r:02X}"


def write_ass_from_subs(
    subs_data: list,
    ass_path: str,
    font_path: str,
    font_size: int,
    primary_rgb: Tuple[int, int, int] = (255, 255, 255),
    secondary_rgb: Tuple[int, int, int] = (128, 0, 228),
    outline_rgb: Tuple[int, int, int] = (0, 0, 0),
    outline_px: int = 2,
    shadow_px: int = 0,
    align: int = 2,
    play_res_x: int = 854,
    play_res_y: int = 480,
) -> None:
    """Write ASS where each event is a ~5-word group with karaoke timing from subs_data."""
    fontname = font_name_from_path(font_path)
    primary = _ass_bgr_color(*primary_rgb)
    secondary = _ass_bgr_color(*secondary_rgb)
    outline = _ass_bgr_color(*outline_rgb)
    back = _ass_bgr_color(0, 0, 0, alpha=255)

    lines: list[str] = []
    lines.append("[Script Info]")
    lines.append("ScriptType: v4.00+")
    lines.append("WrapStyle: 2")
    lines.append(f"PlayResX: {play_res_x}")
    lines.append(f"PlayResY: {play_res_y}")
    lines.append("")
    lines.append("[V4+ Styles]")
    lines.append("Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,"
                 "Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,"
                 "Alignment,MarginL,MarginR,MarginV,Encoding")
    margin_v = max(30, int(play_res_y * 0.08))
    style = (
        f"Style: Default,{fontname},{font_size},{primary},{secondary},{outline},{back},"
        f"0,0,0,0,100,100,0,0,1,{outline_px},{shadow_px},{align},40,40,{margin_v},0"
    )
    lines.append(style)
    lines.append("")
    lines.append("[Events]")
    lines.append("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text")

    def ts(t: float) -> str:
        h = int(t // 3600)
        m = int((t % 3600) // 60)
        s = t % 60
        return f"{h:d}:{m:02d}:{s:06.3f}".replace(".", ",")

    last_end_s = 0.0
    for (sub_s, sub_e), (_text, words, rel_t, _seg_s, _seg_e) in subs_data:
        text_line = "{\\q2} "
        total_cs = 0
        for idx, w in enumerate(words):
            wtxt = str(w).replace("{", "(").replace("}", ")").replace("\\N", " ")
            wdur = max(0.001, float(rel_t[idx][1]) - float(rel_t[idx][0]))
            # use floor to avoid extending past segment
            k = max(1, int(math.floor(wdur * 100)))
            total_cs += k
            text_line += f"{{\\k{k}}}{wtxt} "
        start_s = max(sub_s, last_end_s)
        rend_expected = sub_s + (total_cs / 100.0)
        end_s = min(sub_e, rend_expected)
        if end_s <= start_s:
            end_s = start_s + 0.01
        lines.append(f"Dialogue: 0,{ts(start_s)},{ts(end_s)},Default,,0,0,0,,{text_line.strip()}")
        last_end_s = end_s

    os.makedirs(os.path.dirname(ass_path), exist_ok=True)
    with open(ass_path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines) + "\n")

def write_ass_from_whisper(
    audio_path: str,
    ass_path: str,
    font_path: str,
    font_size: int,
    primary_rgb: Tuple[int, int, int] = (255, 255, 255),
    secondary_rgb: Tuple[int, int, int] = (128, 0, 228),
    outline_rgb: Tuple[int, int, int] = (0, 0, 0),
    outline_px: int = 2,
    shadow_px: int = 0,
    align: int = 2,  # bottom-center
    play_res_x: int = 854,
    play_res_y: int = 480,
    model_size: str = "tiny",
) -> None:
    """Transcribe audio and write ASS with karaoke (\k tags) aligned to word timings."""
    model = _get_whisper_model(model_size=model_size, device_preference="cuda")
    out = model.transcribe(
        audio_path,
        word_timestamps=True,
        temperature=0.0,
        beam_size=None,
        best_of=None,
        condition_on_previous_text=False,
    )
    segments = out.get("segments", [])

    fontname = font_name_from_path(font_path)
    primary = _ass_bgr_color(*primary_rgb)
    secondary = _ass_bgr_color(*secondary_rgb)
    outline = _ass_bgr_color(*outline_rgb)
    back = _ass_bgr_color(0, 0, 0, alpha=255)

    lines: list[str] = []
    lines.append("[Script Info]")
    lines.append("ScriptType: v4.00+")
    lines.append(f"PlayResX: {play_res_x}")
    lines.append(f"PlayResY: {play_res_y}")
    lines.append("")
    lines.append("[V4+ Styles]")
    lines.append("Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,"
                 "Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,"
                 "Alignment,MarginL,MarginR,MarginV,Encoding")
    margin_v = max(30, int(play_res_y * 0.08))
    style = (
        f"Style: Default,{fontname},{font_size},{primary},{secondary},{outline},{back},"
        f"0,0,0,0,100,100,0,0,1,{outline_px},{shadow_px},{align},40,40,{margin_v},0"
    )
    lines.append(style)
    lines.append("")
    lines.append("[Events]")
    lines.append("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text")

    def ts(t: float) -> str:
        h = int(t // 3600)
        m = int((t % 3600) // 60)
        s = t % 60
        return f"{h:d}:{m:02d}:{s:06.3f}".replace(".", ",")

    last_end_ws = 0.0
    for seg in segments:
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start + 1.0))
        words = []
        if "words" in seg and seg["words"]:
            words = [w for w in seg["words"] if str(w.get("word", "")).strip()]
        text_line = ""
        dur_cs_total = 0
        for w in words:
            wtxt = str(w.get("word", "")).strip()
            # Escape ASS special chars
            wtxt = wtxt.replace("{", "(").replace("}", ")")
            wdur = max(0.01, float(w.get("end", 0.0)) - float(w.get("start", 0.0)))
            # use floor to avoid summation drifting beyond real end
            k = max(1, int(math.floor(wdur * 100)))  # centiseconds
            dur_cs_total += k
            text_line += f"{{\\k{k}}}{wtxt} "
        if not text_line:
            # Fallback to plain text if no word timings
            raw = str(seg.get("text", "")).strip().replace("{", "(").replace("}", ")")
            text_line = raw
        # End time equals min(real end, sum of karaoke)
        rend = min(end, (start + dur_cs_total / 100.0) if dur_cs_total > 0 else end)
        # prevent overlaps across events
        start_adj = max(start, last_end_ws)
        if rend <= start_adj:
            rend = start_adj + 0.01
        out_text = ("{\\q2} " + text_line.strip()).strip()
        lines.append(f"Dialogue: 0,{ts(start_adj)},{ts(rend)},Default,,0,0,0,,{out_text}")
        last_end_ws = rend

    os.makedirs(os.path.dirname(ass_path), exist_ok=True)
    with open(ass_path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines) + "\n")


def build_video(
    audio_path: str,
    background_dir: str,
    effect_path: str,
    font_path: str,
    highlight_color: Tuple[int, int, int],
    output_path: str,
    max_duration_sec: Optional[float] = None,
    subtitle_mode: str = "animated",  # "default" | "animated" | "ass" | "none"
    project_dir: Optional[str] = None,
    quiet: bool = False,
    mirror_bg: bool = False,
    mirror_eff: bool = False,
    zoom_bg: float = 1.0,
    zoom_eff: float = 1.0,
    prefer_cpu_filters: bool = False,
    bg_audio_mix_ratio: Optional[float] = None,
) -> None:
    t_start = time.time()
    # Prefer normalized 720p assets if present to avoid repeated rescaling
    def _maybe_normalized_dir(src_dir: str, base_assets_dir_name: str) -> str:
        # e.g. assets/videos/walking -> assets/videos_720p/walking (if exists)
        try:
            abs_src = os.path.abspath(src_dir)
            assets_root = os.path.abspath(os.path.join(PROJECT_ROOT, "assets"))
            if abs_src.startswith(assets_root):
                rel = os.path.relpath(abs_src, assets_root).replace("\\", "/")
                parts = rel.split("/")
                if parts and parts[0] == base_assets_dir_name:
                    normalized_root = os.path.join(assets_root, f"{base_assets_dir_name}_720p")
                    candidate = os.path.join(normalized_root, *parts[1:])
                    if os.path.isdir(candidate):
                        # hide normalized path messages
                        return candidate
        except Exception:
            pass
        return src_dir

    def _maybe_normalized_file(src_file: str, base_assets_dir_name: str) -> str:
        # e.g. assets/effects/vintage.mp4 -> assets/effects_720p/vintage.mp4 (if exists)
        try:
            abs_src = os.path.abspath(src_file)
            assets_root = os.path.abspath(os.path.join(PROJECT_ROOT, "assets"))
            if abs_src.startswith(assets_root):
                rel = os.path.relpath(abs_src, assets_root).replace("\\", "/")
                parts = rel.split("/")
                if parts and parts[0] == base_assets_dir_name:
                    normalized_root = os.path.join(assets_root, f"{base_assets_dir_name}_720p")
                    candidate = os.path.join(normalized_root, *parts[1:])
                    if os.path.isfile(candidate):
                        # hide normalized path messages
                        return candidate
        except Exception:
            pass
        return src_file

    background_dir = _maybe_normalized_dir(background_dir, "videos")
    # Try to resolve original (non-normalized) background dir for audio probing
    def _raw_background_dir(norm_dir: str) -> str:
        try:
            abs_src = os.path.abspath(norm_dir)
            assets_root = os.path.abspath(os.path.join(PROJECT_ROOT, "assets"))
            if abs_src.startswith(assets_root):
                rel = os.path.relpath(abs_src, assets_root).replace("\\", "/")
                parts = rel.split("/")
                if parts and parts[0] == "videos_720p":
                    raw = os.path.join(assets_root, "videos", *parts[1:])
                    if os.path.isdir(raw):
                        return raw
        except Exception:
            pass
        return norm_dir
    raw_bg_dir = _raw_background_dir(background_dir)
    effect_path = _maybe_normalized_file(effect_path, "effects")
    # Audio (primary narration)
    audio_clip = AudioFileClip(audio_path)
    a_dur = audio_clip.duration
    if max_duration_sec is not None:
        a_dur = min(a_dur, float(max_duration_sec))
        audio_clip = audio_clip.subclip(0, a_dur)
    # Дефолт: animated
    subtitle_mode = (subtitle_mode or "animated")

    # Background videos
    vids = [f for f in os.listdir(background_dir) if f.lower().endswith((".mp4", ".avi", ".mov"))]
    if not vids:
        raise FileNotFoundError(f"No videos found in '{background_dir}'")
    # Choose up to 3 clips to create variety
    from random import sample

    chosen = sample(vids, min(3, len(vids)))
    clips = [VideoFileClip(os.path.join(background_dir, v)).without_audio().fx(resize, height=720) for v in chosen]
    base_sum = sum(c.duration for c in clips)
    loops = int(a_dur / max(base_sum, 0.001)) + 1
    bg = concatenate_videoclips(clips * loops).subclip(0, a_dur)
    # Light, low-cost uniqueness on background
    try:
        from moviepy.video.fx.mirror_x import mirror_x as _mirror_x
        from moviepy.video.fx.crop import crop as _crop
        if mirror_bg:
            bg = bg.fx(_mirror_x)
        zb = max(1.0, float(zoom_bg))
        if zb > 1.0:
            tgt_w = int(1280 * zb)
            tgt_h = int(720 * zb)
            bg = bg.fx(resize, newsize=(tgt_w, tgt_h))
            cx, cy = tgt_w / 2, tgt_h / 2
            bg = _crop(bg, width=1280, height=720, x_center=cx, y_center=cy)
    except Exception:
        pass

    # Optional: pre-mix background audio under narration for uniqueness
    mixed_audio_path = None  # type: Optional[str]
    try:
        if bg_audio_mix_ratio is not None and float(bg_audio_mix_ratio) > 0.0:
            try:
                def _pick_bg_audio_source() -> Optional[str]:
                    # 1) chosen background file
                    if chosen:
                        # try normalized path first, then raw counterpart
                        cand_norm = os.path.join(background_dir, chosen[0])
                        cand_raw = os.path.join(raw_bg_dir, chosen[0])
                        for cand in (cand_norm, cand_raw):
                            if os.path.isfile(cand):
                                with VideoFileClip(cand) as clip:
                                    if clip.audio is not None and clip.audio.duration > 0.01:
                                        return cand
                    # 2) any other background file with audio (raw first, then normalized)
                    for dir_try in (raw_bg_dir, background_dir):
                        for v in os.listdir(dir_try):
                            p = os.path.join(dir_try, v)
                            if os.path.isfile(p) and v.lower().endswith((".mp4", ".mov", ".avi")):
                                try:
                                    with VideoFileClip(p) as clip:
                                        if clip.audio is not None and clip.audio.duration > 0.01:
                                            return p
                                except Exception:
                                    pass
                    # 3) effect file as a last resort
                    try:
                        if os.path.isfile(effect_path):
                            with VideoFileClip(effect_path) as clip:
                                if clip.audio is not None and clip.audio.duration > 0.01:
                                    return effect_path
                    except Exception:
                        pass
                    return None

                src = _pick_bg_audio_source()
                if src is not None:
                    with VideoFileClip(src) as _bg_src_clip:
                        bg_a = _bg_src_clip.audio
                        if bg_a is not None and audio_clip is not None:
                            rep = int(a_dur / max(0.001, bg_a.duration)) + 1
                            from moviepy.audio.AudioClip import concatenate_audioclips as _concat_a
                            tiled = _concat_a([bg_a] * max(1, rep)).subclip(0, a_dur)
                            bg_scaled = tiled.volumex(max(0.0, min(1.0, float(bg_audio_mix_ratio))))
                            from moviepy.audio.AudioClip import CompositeAudioClip as _CompA  # type: ignore
                            comp = _CompA([audio_clip, bg_scaled]).set_duration(a_dur)
                            mixed_audio_path = os.path.join(project_dir or os.path.dirname(output_path), "_audio_mixed.wav")
                            # ensure mono 24k to match TTS if needed
                            comp.write_audiofile(mixed_audio_path, fps=24000, codec="pcm_s16le", nbytes=2, buffersize=2000, verbose=False, logger=None)
                            try:
                                audio_clip.close()
                            except Exception:
                                pass
                            # Reload mixed track and boost a little to avoid accidental near-silence
                            audio_clip = AudioFileClip(mixed_audio_path).volumex(1.0)
                # else: no audio source found → skip mix silently
            except Exception:
                # do not fail render if mix fails
                mixed_audio_path = None
    except Exception:
        mixed_audio_path = None

    # Prepare to apply overlay effect later via ffmpeg (GPU) for speed
    if not os.path.isfile(effect_path):
        raise FileNotFoundError(f"Effect not found: {effect_path}")

    # Determine effect opacity (0..1). Prefer explicit info from project_dir if available.
    effect_opacity = None  # type: Optional[float]
    try:
        if project_dir is not None:
            from ytstory.status import read_info  # type: ignore
            info = read_info(project_dir)
            raw = (info.get("fx_effect_opacity") or info.get("effect_opacity") or "").strip()
            if raw:
                try:
                    effect_opacity = float(raw)
                except Exception:
                    effect_opacity = None
    except Exception:
        effect_opacity = None
    if effect_opacity is None:
        effect_opacity = 0.3
    try:
        effect_opacity = max(0.0, min(1.0, float(effect_opacity)))
    except Exception:
        effect_opacity = 0.3
    op_str = f"{effect_opacity:.3f}"

    # Optional: disable overlay effect entirely (env or info)
    disable_overlay = False
    try:
        env_flag = os.getenv("YT_DISABLE_OVERLAY", "").strip().lower()
        if env_flag in ("1", "true", "yes", "y"):
            disable_overlay = True
    except Exception:
        pass
    try:
        if project_dir is not None:
            from ytstory.status import read_info  # type: ignore
            meta_flag = (read_info(project_dir).get("fx_disable_overlay") or "").strip().lower()
            if meta_flag in ("1", "true", "yes", "y"):
                disable_overlay = True
    except Exception:
        pass

    # Subtitles
    ass_path = None
    t_subs_start = time.time()
    if subtitle_mode == "animated":
        # Вернуть анимированные сабы (MoviePy) — используем word-level данные и SubtitlesClip
        subs_data = generate_subtitles(audio_path, model_size="small", device_preference="cuda")
    else:
        # Фиксируем только animated; для прочих режимов не генерируем сабы
        subs_data = []
    t_subs_end = time.time()
    # suppress subtitle timing print in quiet mode and in render worker output

    text_cache: dict[tuple, TextClip] = {}

    def factory(pack):
        # one-line fallback
        if isinstance(pack, str):
            # Use explicit font file path to avoid relying on system-installed font names
            return TextClip(pack, font=font_path, fontsize=80, color="white", method="label")

        subtitle_text, words, w_times, seg_s, seg_e = pack
        fs = 60
        # Use full font file path to enforce per-variant font selection
        font = font_path
        sw, stroke_c = 2, "black"
        hl_color = highlight_color
        max_w, line_h = bg.w * 0.9, fs * 1.25
        pad_x, pad_y = 18, 12
        min_scale = 0.96

        space_w, _ = measure_word(" ", font_path, fs, sw)
        lines, cur = [], []
        for w in words:
            test = sum(measure_word(t, font_path, fs, sw)[0] for t in cur + [w]) + space_w * len(cur)
            if test > max_w:
                lines.append(cur)
                cur = [w]
            else:
                cur.append(w)
        if cur:
            lines.append(cur)

        txt_clips, bg_clips, y = [], [], 0
        gidx = 0
        for ln in lines:
            objs = []
            for w in ln:
                rel_s, rel_e = w_times[gidx]
                key = (w, font, fs, sw, stroke_c)
                if key in text_cache:
                    tclip = text_cache[key]
                else:
                    tclip = TextClip(
                        w,
                        font=font,
                        fontsize=fs,
                        color="white",
                        stroke_color=stroke_c,
                        stroke_width=sw,
                        method="label",
                    )
                    text_cache[key] = tclip
                objs.append(dict(txt=tclip, w=tclip.w, h=tclip.h, rel_s=rel_s, rel_e=rel_e, word=w))
                gidx += 1

            line_w = sum(o["w"] for o in objs) + space_w * (len(objs) - 1)
            x = (max_w - line_w) / 2

            for o in objs:
                txt_clips.append(o["txt"].set_position((x, y)))

                def even(n: int) -> int:
                    return n + (n % 2)

                base_w = even(int(np.ceil((o["w"] + pad_x) / min_scale)))
                base_h = even(int(np.ceil((o["h"] + pad_y) / min_scale)))
                radius = int(base_h * 0.30)

                mask = Image.new("L", (base_w, base_h), 0)
                ImageDraw.Draw(mask).rounded_rectangle((0, 0, base_w, base_h), radius=radius, fill=255)
                bg_rect = ColorClip((base_w, base_h), color=hl_color).set_mask(
                    ImageClip(np.array(mask) / 255.0, ismask=True)
                )

                dur = o["rel_e"] - o["rel_s"]

                def zoom(t, d):
                    # Guard against zero/NaN durations to avoid NaNs in resize
                    if d is None or not np.isfinite(d) or d <= 0:
                        return 1.0
                    p = t / d
                    if not np.isfinite(p):
                        return 1.0
                    p = max(0.0, min(1.0, p))
                    return min_scale + (1 - min_scale) * (p if p < 0.5 else 1 - p)

                size_fn = lambda t, d=dur, bw=base_w, bh=base_h: (int(bw * zoom(t, d)), int(bh * zoom(t, d)))
                cx, cy = x + o["w"] / 2, y + o["h"] / 2
                bg_rect = (
                    bg_rect.fx(resize, size_fn)
                    .set_position(lambda t, cx=cx, cy=cy, sf=size_fn: (cx - sf(t)[0] / 2, cy - sf(t)[1] / 2))
                    .set_start(seg_s + o["rel_s"]).set_duration(dur)
                )
                bg_clips.append(bg_rect)

                x += o["w"] + space_w
            y += line_h

        return CompositeVideoClip(bg_clips + txt_clips, size=(int(max_w), int(y)))

    if subtitle_mode == "animated":
        subtitles = (
            SubtitlesClip(subs_data, factory)
            .set_position(("center", "center"))
            .set_duration(a_dur)
        )
        final = CompositeVideoClip([bg.set_audio(audio_clip), subtitles]).set_duration(a_dur)
    else:
        # no subtitles; effect later via ffmpeg
        final = CompositeVideoClip([bg.set_audio(audio_clip)])
    # Ensure exact 720p with even width (1280x720) when using MoviePy path
    base_path = None
    if final is not None:
        final = final.fx(resize, newsize=(1280, 720)).set_duration(a_dur)
        # Write base video (with audio and animated subs if any) to a temp file for later effect overlay
        base_path = os.path.join(project_dir or os.path.dirname(output_path), "base_no_effect.mp4")
        try:
            # Lightweight progress output
            if not quiet:
                print("Writing base video …")
            final.write_videofile(
                base_path,
                fps=30,
                codec="h264_nvenc",
                audio=True,
                audio_codec="aac",
                preset="p1",
                ffmpeg_params=["-cq", "23", "-bf", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
                threads=os.cpu_count() or 4,
                temp_audiofile=os.path.join(project_dir or os.path.dirname(output_path), "_temp_audio.m4a"),
                remove_temp=True,
                verbose=False,
                logger="bar",
            )
        finally:
            try:
                final.close()
            except Exception:
                pass
        # If overlay disabled: use base video as final and return immediately
        if disable_overlay:
            try:
                os.replace(base_path, output_path)
            except Exception:
                import shutil as _sh
                _sh.copyfile(base_path, output_path)
            if not quiet:
                print("Overlay disabled → using base_no_effect as final output")
            return
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    # Prefer NVENC encode for speed; fallback to CPU x264
    # Не завязываемся на torch.cuda.is_available(): пробуем NVENC всегда, при ошибке откатываемся
    use_nvenc = True

    # ASS-путь удалён: всегда идём по MoviePy → ffmpeg overlay пути ниже

    # Overlay effect via ffmpeg (GPU if available), then optional ASS
    eff_arg = effect_path.replace("\\", "/")
    # Ensure base_path exists for two-pass path; for ASS one-pass we returned earlier
    # Loop effect to match base length; scale to 720p (cover) and blend screen
    # Determine encoder
    vcodec = "h264_nvenc" if use_nvenc else "libx264"
    preset = "p1" if use_nvenc else "ultrafast"
    rate_flag = "-cq" if use_nvenc else "-crf"
    rate_val = "23"

    # Build filter_complex variants: GPU-pref (scale_cuda) and CPU fallback (scale)
    # Optional transforms for effect overlay path (base is pre-rendered MoviePy clip)
    ze = max(1.0, float(zoom_eff))
    zwe_w, zwe_h = int(1280 * ze), int(720 * ze)
    base_ops_gpu = "format=nv12,hwupload_cuda,scale_cuda=1280:720:interp_algo=lanczos:force_original_aspect_ratio=increase,setsar=1,crop=1280:720,hwdownload,format=nv12"
    eff_ops_gpu = "format=nv12,hwupload_cuda,scale_cuda=%d:%d:interp_algo=lanczos:force_original_aspect_ratio=increase,setsar=1,crop=1280:720" % (zwe_w, zwe_h)
    if mirror_eff:
        eff_ops_gpu = "hflip," + eff_ops_gpu
    eff_ops_gpu += ",hwdownload,format=nv12,lutyuv=y='if(lt(val,50),0,val)'"
    # Subtle contrast/brightness for two-pass path as well
    contrast_factor2 = 1.0
    try:
        if project_dir is not None:
            from ytstory.status import read_info  # type: ignore
            meta3 = read_info(project_dir)
            rawc2 = (meta3.get("fx_contrast") or "").strip()
            if rawc2:
                contrast_factor2 = float(rawc2)
    except Exception:
        contrast_factor2 = 1.0
    try:
        contrast_factor2 = max(0.99, min(1.01, float(contrast_factor2)))
    except Exception:
        contrast_factor2 = 1.0
    bright_comp2 = 0.00 if abs(contrast_factor2 - 1.0) < 1e-3 else (0.004 * (1.0 - 1.0/contrast_factor2))
    eq_chain2 = f"eq=saturation=1.02:contrast={contrast_factor2:.4f}:brightness={bright_comp2:.4f}"
    gpu_filter_complex = (
        f"[1:v]{base_ops_gpu}[base];"
        f"[0:v]{eff_ops_gpu}[eff];"
        f"[base]format=yuv444p[ba4];[eff]format=yuv444p[ef4];"
        f"[ba4][ef4]blend=c0_expr='(1-{op_str})*A+{op_str}*if(gt(B,A),B,A)':c1_expr='A':c2_expr='A':shortest=1,format=yuv420p,fade=t=in:st=0:d=2[v]"
    )
    base_ops_cpu = "scale=1280:720:flags=lanczos:force_original_aspect_ratio=increase,setsar=1,crop=1280:720,format=yuv420p"
    eff_ops_cpu = "scale=%d:%d:flags=lanczos:force_original_aspect_ratio=increase,setsar=1,crop=1280:720,format=yuv420p,lutyuv=y='if(lt(val,50),0,val)'" % (zwe_w, zwe_h)
    if mirror_eff:
        eff_ops_cpu = "hflip," + eff_ops_cpu
    cpu_filter_complex = (
        f"[1:v]{base_ops_cpu}[base];"
        f"[0:v]{eff_ops_cpu}[eff];"
        f"[base]format=yuv444p[ba4c];[eff]format=yuv444p[ef4c];"
        f"[ba4c][ef4c]blend=c0_expr='(1-{op_str})*A+{op_str}*if(gt(B,A),B,A)':c1_expr='A':c2_expr='A':shortest=1,format=yuv420p,fade=t=in:st=0:d=2[v]"
    )

    def _run_ffmpeg(vcodec_name: str, preset_name: str, rate_switch: str, rate_value: str, use_gpu_filters: bool) -> None:
        flt = gpu_filter_complex if use_gpu_filters else cpu_filter_complex
        cmd = [
            "ffmpeg", "-y",
        ]
        if quiet:
            cmd += ["-v", "error", "-hide_banner"]
        # Robust path: no cuvid; rely on hwupload_cuda in filters
        cmd += [
            "-stream_loop", "-1", "-i", eff_arg,
            "-i", base_path,
        ]
        # Optionally add bg audio as separate input and amix it with base audio
        use_amix = False
        try:
            cand_fallback = None
            if chosen:
                p_raw = os.path.join(raw_bg_dir, chosen[0])
                p_norm = os.path.join(background_dir, chosen[0])
                cand_fallback = p_raw if os.path.isfile(p_raw) else (p_norm if os.path.isfile(p_norm) else None)
            use_amix = (cand_fallback is not None) and (mixed_audio_path is None) and (bg_audio_mix_ratio is not None) and (float(bg_audio_mix_ratio) > 0.0)
        except Exception:
            use_amix = False
        if use_amix:
            cmd_amix = cmd[:]
            # insert extra input
            cmd_amix += ["-stream_loop", "-1", "-i", cand_fallback]  # index 2
            # build combined filter_complex string (append audio chain)
            a_vol_main = 1.0
            try:
                a_vol_bg = max(0.0, min(5.0, float(bg_audio_mix_ratio)))
            except Exception:
                a_vol_bg = 1.0
            flt2 = flt + f";[1:a]volume={a_vol_main:.3f}[a1];[2:a]volume={a_vol_bg:.3f}[a2];[a1][a2]amix=inputs=2:duration=first:dropout_transition=0[aout]"
            cmd_amix += [
                "-filter_complex", flt2,
                "-map", "[v]", "-map", "[aout]",
                "-c:v", vcodec_name, "-preset", preset_name, rate_switch, rate_value,
                "-rc-lookahead", "20", "-spatial_aq", "1", "-temporal_aq", "1", "-aq-strength", "8",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-movflags", "+faststart",
                "-shortest",
                output_path,
            ]
            subprocess.run(cmd_amix, check=True)
            return
        else:
            cmd += [
                "-filter_complex", flt,
                "-map", "[v]", "-map", "1:a?",
                "-c:v", vcodec_name, "-preset", preset_name, rate_switch, rate_value,
                "-rc-lookahead", "20", "-spatial_aq", "1", "-temporal_aq", "1", "-aq-strength", "8",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-movflags", "+faststart",
                "-shortest",
                output_path,
            ]
            subprocess.run(cmd, check=True)

    t_ffmpeg_start = time.time()
    try:
        if prefer_cpu_filters:
            _run_ffmpeg(vcodec, preset, rate_flag, rate_val, False)
        else:
            # Пытаемся финальную сборку с NVENC (GPU filters)
            _run_ffmpeg(vcodec, preset, rate_flag, rate_val, True)
    except Exception:
        try:
            # Попробуем NVENC с CPU-фильтрами
            _run_ffmpeg(vcodec, preset, rate_flag, rate_val, False)
        except Exception:
            # Откат на CPU libx264 и CPU-фильтры
            _run_ffmpeg("libx264", "ultrafast", "-crf", "23", False)
    finally:
        t_ffmpeg_end = time.time()
        if not quiet:
            print(f"Final compose time: {t_ffmpeg_end - t_ffmpeg_start:.1f}s")
        # Cleanup temp base
        try:
            os.remove(base_path)
        except Exception:
            pass

    # Log total render time
    t_end = time.time()
    if not quiet:
        print(f"Render time (video only): {t_end - t_start:.1f}s")


# ===== Project helpers =====
def find_next_project_dir(base_dir: str = "final", prefix: str = "project") -> str:
    os.makedirs(base_dir, exist_ok=True)
    existing = [name for name in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, name))]
    max_n = 0
    # accept suffixes like "project12 tts" or "project12_done"
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)(?:\b.*)?$")
    for name in existing:
        m = pattern.match(name)
        if m:
            try:
                num = int(m.group(1))
                if num > max_n:
                    max_n = num
            except ValueError:
                pass
    return os.path.join(base_dir, f"{prefix}{max_n + 1}")


def _project_base_name(name: str, prefix: str = "project") -> str:
    m = re.match(rf"^{re.escape(prefix)}(\d+)", name)
    if m:
        return f"{prefix}{m.group(1)}"
    return name


def rename_project_dir(project_dir: str, phase_tag: str) -> str:
    """Rename project folder to include short phase tag (e.g., 'project12 tts').

    Returns new absolute path. If already has a tag, it will be replaced.
    """
    base_dir = os.path.dirname(os.path.abspath(project_dir))
    old_name = os.path.basename(project_dir)
    base_name = _project_base_name(old_name)
    new_name = f"{base_name} {phase_tag.strip().lower()}"
    new_path = os.path.join(base_dir, new_name)
    if os.path.abspath(project_dir) == new_path:
        return new_path
    try:
        os.replace(project_dir, new_path)
    except Exception:
        # fallback: if target exists, append timestamp
        ts = datetime.now().strftime("%H%M%S")
        new_path = os.path.join(base_dir, f"{new_name}-{ts}")
        os.replace(project_dir, new_path)
    return new_path


def main() -> int:
    print("=== Full Video Maker (LLM + TTS + Video) ===")
    # Detect HW and write profile (без авто-настройки окружения)
    try:
        profile = detect_profile()
        hw_path = os.path.join(PROJECT_ROOT, "final", "hardware_profile.json")
        save_profile(profile, hw_path)
        print(f"HW profile saved → {hw_path}")
    except Exception:
        pass
    # CLI args for non-interactive run
    ap = argparse.ArgumentParser(description="Generate story, TTS and final video")
    ap.add_argument("--topic", default=None, help="Story topic")
    ap.add_argument("--target_words", type=int, default=None, help="Approximate total words")
    ap.add_argument("--voice", dest="voice_path", default=None, help="Reference voice file path")
    ap.add_argument("--background", dest="background_dir", default=None, help="Background videos directory")
    ap.add_argument("--effect", dest="effect_path", default=None, help="Overlay effect file (mp4)")
    ap.add_argument("--font", dest="font_path", default=None, help="Font file for subtitles (ttf/otf)")
    ap.add_argument("--color", dest="color", default=None, help="Subtitle highlight color (#RRGGBB or R,G,B)")
    ap.add_argument("--mode", dest="mode", choices=["default", "animated", "ass", "none"], default=None, help="Subtitle mode")
    ap.add_argument("--test", action="store_true", help="Test mode: shorter text (~200 words) and max 30s video")
    args, _unknown = ap.parse_known_args()
    # Non-interactive mode: avoid prompts and use defaults
    non_interactive = bool(args.test or os.environ.get("YTSTORY_NONINTERACTIVE", "") == "1" or not sys.stdin.isatty())

    # Inputs (prompt if not provided)
    topic = args.topic or (prompt_with_default("Enter story topic", "A life-changing secret revealed after years") if not non_interactive else "A life-changing secret revealed after years")
    if args.test:
        # Force short target for quick iteration
        target_words = args.target_words or 200
    else:
        target_words = args.target_words or prompt_int_with_default("Approximate total words", 3800, 200, 10000)

    if args.voice_path and os.path.isfile(args.voice_path):
        voice_path = args.voice_path
    else:
        voice_path = prompt_voice_file(os.path.join("assets", "audio", "voices"))

    if args.background_dir and os.path.isdir(args.background_dir):
        background_dir = args.background_dir
    else:
        background_dir = prompt_background_dir(os.path.join("assets", "videos"))

    if args.effect_path and os.path.isfile(args.effect_path):
        effect_path = args.effect_path
    else:
        effect_path = prompt_effect_file(os.path.join("assets", "effects"))

    if args.font_path and os.path.isfile(args.font_path):
        font_path = args.font_path
    else:
        font_path = prompt_font_file(os.path.join("assets", "fonts"))

    default_color = "#8000E4"  # current purple
    if args.color:
        color_value = args.color
    elif non_interactive:
        color_value = default_color
    else:
        color_value = prompt_with_default("Subtitle highlight color (name/#RRGGBB/R,G,B)", default_color)
    try:
        hl_color = parse_color(color_value)
    except Exception as e:
        print(f"Invalid color, falling back to {default_color} ({e})")
        hl_color = parse_color(default_color)

    # Create project dir
    project_dir = find_next_project_dir(base_dir="final", prefix="project")
    os.makedirs(project_dir, exist_ok=True)
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"Project directory: {project_dir} (created {created_at})")

    # 1) Generate story text (fast streaming with live progress)
    t_story_start = time.time()
    model_name = "llama3.2:3b"
    print(f"Using LLM model: {model_name}")
    def _on_progress(curr: int, total: int, elapsed: float) -> None:
        pct = 0 if total <= 0 else min(1.0, curr / max(1, total))
        bar_len = 30
        filled = int(pct * bar_len)
        bar = "#" * filled + "-" * (bar_len - filled)
        try:
            print(f"\r[{bar}] {pct*100:5.1f}% | {curr}/{total} words | t+{int(elapsed):02d}s", end="", flush=True)
        except Exception:
            pass
    print("Fast streaming generation …")
    story_text = story_gen.generate_story_streaming(
        topic=topic,
        target_words=target_words,
        model_name=model_name,
        on_progress=_on_progress,
    )
    print()  # newline after progress
    t_story_end = time.time()

    story_txt_path = os.path.join(project_dir, "story.txt")
    if args.test:
        # Жестко ограничиваем итоговый текст до ~200 слов после генерации
        story_text = truncate_text_to_n_words_preserve_layout(story_text, 200)
    with open(story_txt_path, "w", encoding="utf-8") as f:
        f.write(story_text)
    print(f"Saved text -> {story_txt_path}")

    # 2) TTS
    t_tts_start = time.time()
    print("Loading TTS model (XTTS v2)…")
    model_id = "tts_models/multilingual/multi-dataset/xtts_v2"
    # Ask performance-related params
    if non_interactive:
        max_chars = 500 if args.test else 800
        silence_ms = 200
        preferred_device = "cuda"
    else:
        max_chars = prompt_int_with_default("Max characters per TTS chunk", 800 if not args.test else 500, 200, 2000)
        silence_ms = int(prompt_float_with_default("Silence between chunks (ms)", 200, 0, 1000))
        # Prefer GPU if available
        preferred_device = prompt_with_default("TTS device (cuda/cpu/auto)", "cuda")
    device_arg: Optional[str]
    if preferred_device.lower() == "auto":
        device_arg = None
    elif preferred_device.lower() in ("cuda", "cpu"):
        device_arg = preferred_device.lower()
    else:
        device_arg = None

    tts = None
    device = "cpu"
    t_load = time.time()
    try:
        tts, device = load_tts_model(model_id, device_arg)
    except Exception as e:
        print(f"Device '{preferred_device}' load failed: {e}\nRetrying on CPU …")
        try:
            tts, device = load_tts_model(model_id, "cpu")
        except Exception as e2:
            raise SystemExit(
                "XTTS load failed on CPU as well: "
                + str(e2)
                + "\nVoice cloning requires XTTS. Please update your environment: \n"
                + "pip install -U TTS transformers torch torchaudio\n"
                + "Or pin known-good versions: TTS==0.21.3 transformers==4.43.4 torch==2.3.1 torchaudio==2.3.1"
            )
    print(f"TTS on {device}")
    print(f"TTS load time: {time.time() - t_load:.2f}s")

    t_chunk = time.time()
    chunks = split_text_to_chunks(story_text, max_chars=max_chars)
    print(f"Chunking time: {time.time() - t_chunk:.2f}s (chunks={len(chunks)})")
    print(f"TTS: {len(chunks)} chunks, max_chars={max_chars}, silence_ms={silence_ms}")
    try:
        if device == "cpu":
            workers = 2 if non_interactive else prompt_int_with_default("CPU workers for TTS (1=no parallel)", 2, 1, 8)
            if workers > 1:
                print(f"Starting CPU parallel TTS with {workers} workers …")
                audio, sr = synthesize_chunks_parallel(
                    model_name=model_id,
                    chunks=chunks,
                    language="en",
                    speaker_wav=voice_path,
                    silence_ms=silence_ms,
                    num_workers=workers,
                )
            else:
                audio, sr = synthesize_chunks(
                    tts=tts,
                    chunks=chunks,
                    language="en",
                    speaker_wav=voice_path,
                    silence_ms=silence_ms,
                    segments_dir=None,
                    speaker=None,
                )
        else:
            # On GPU process sequentially (model is heavy and parallelization gives little gain)
            print("Starting GPU TTS …")
            audio, sr = synthesize_chunks(
                tts=tts,
                chunks=chunks,
                language="en",
                speaker_wav=voice_path,
                silence_ms=silence_ms,
                segments_dir=None,
                speaker=None,
            )
    except Exception as e:
        raise SystemExit(
            "TTS synthesis failed (XTTS voice cloning). Selected voice: "
            + os.path.basename(voice_path)
            + "\nError: "
            + str(e)
            + "\nFix your environment for XTTS (voice cloning):\n"
            + "pip install -U TTS transformers torch torchaudio\n"
            + "or pin versions: TTS==0.21.3 transformers==4.43.4 torch==2.3.1 torchaudio==2.3.1"
        )

    audio_out = os.path.join(project_dir, "story.wav")
    t_write = time.time()
    write_wav(audio_out, audio, sr)
    print(f"Audio write time: {time.time() - t_write:.2f}s")
    print(f"Saved audio -> {audio_out}")
    t_tts_end = time.time()

    # 3) Video (full length)
    t_render_start = time.time()
    output_video = os.path.join(project_dir, "video.mp4")
    print("Building video…")
    build_video(
        audio_path=audio_out,
        background_dir=background_dir,
        effect_path=effect_path,
        font_path=font_path,
        highlight_color=hl_color,
        output_path=output_video,
        max_duration_sec=30.0 if args.test else None,
        subtitle_mode=(args.mode or "default"),
    )
    print(f"Saved video → {output_video}")
    t_render_end = time.time()

    # Timing summary
    story_s = t_story_end - t_story_start
    tts_s = t_tts_end - t_tts_start
    render_s = t_render_end - t_render_start
    total_s = story_s + tts_s + render_s
    print(f"Timing: story={story_s:.1f}s, tts={tts_s:.1f}s, render={render_s:.1f}s, total={total_s:.1f}s")

    # 4) Metadata
    info_path = os.path.join(project_dir, "info.txt")
    with open(info_path, "w", encoding="utf-8") as f:
        f.write(f"Created: {created_at}\n")
        f.write(f"Topic: {topic}\n")
        f.write(f"Target words: {target_words}\n")
        f.write(f"Voice file: {voice_path}\n")
        f.write(f"Background dir: {background_dir}\n")
        f.write(f"Effect file: {effect_path}\n")
        f.write(f"Font file: {font_path}\n")
        f.write(f"Highlight color: {hl_color}\n")
        f.write(f"LLM model: {model_name}\n")
        f.write("TTS model: tts_models/multilingual/multi-dataset/xtts_v2\n")
        # Generate scene description 4–6 sentences + CTR alternatives
        try:
            best_prompt, all_prompts = story_gen.generate_clickable_thumbnail_scenes(story_text, model_name=model_name, num_options=3)
            scene_summary = story_gen.extract_thumbnail_scene_sentences(story_text, model_name=model_name, num_sentences=5)
            if scene_summary:
                f.write(f"thumbnail_scene: {scene_summary}\n")
            if all_prompts:
                f.write("thumbnail_scene_alternatives: " + " | ".join(all_prompts) + "\n")
        except Exception:
            pass

    print("All done.")
    print(f"Folder: {project_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


