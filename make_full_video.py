import os
import math
import re
import sys
import time
from datetime import datetime
import argparse
import threading
import inspect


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
try:
    from moviepy.config import change_settings  # type: ignore
except Exception:  # moviepy>=2.0 may not expose change_settings
    change_settings = None  # type: ignore
import subprocess
try:
    # MoviePy v2 recommends importing from top-level
    from moviepy import (
        VideoFileClip,
        AudioFileClip,
        TextClip,
        ColorClip,
        ImageClip,
        CompositeVideoClip,
        concatenate_videoclips,
    )
    try:
        from moviepy import VideoClip as _MPVideoClip  # type: ignore
    except Exception:  # pragma: no cover
        from moviepy.video.VideoClip import VideoClip as _MPVideoClip  # type: ignore
except Exception:
    # Fallback for older MoviePy layouts
    from moviepy.video.io.VideoFileClip import VideoFileClip  # type: ignore
    from moviepy.audio.io.AudioFileClip import AudioFileClip  # type: ignore
    from moviepy.video.compositing.concatenate import concatenate_videoclips  # type: ignore
    from moviepy.video.VideoClip import TextClip, ColorClip, ImageClip  # type: ignore
    from moviepy.video.VideoClip import VideoClip as _MPVideoClip  # type: ignore
    from moviepy.video.compositing.CompositeVideoClip import CompositeVideoClip  # type: ignore
try:
    from moviepy.video.tools.subtitles import SubtitlesClip  # type: ignore
except Exception:
    # v2: subtitles tools may be accessible from top-level import path after above import block
    from moviepy import SubtitlesClip  # type: ignore
try:
    # v1 path
    from moviepy.video.fx.resize import resize  # type: ignore
except Exception:
    # v2: resize effect likely imported from top-level moviepy
    try:
        from moviepy import resize  # type: ignore
    except Exception:
        resize = None  # type: ignore

# ---- MoviePy v1/v2 compatibility helpers ----
def _clip_subclip(clip, start_t: float, end_t: float):
    """Return a subclip between start_t and end_t for MoviePy v1/v2."""
    if hasattr(clip, "subclip"):
        return clip.subclip(start_t, end_t)
    if hasattr(clip, "subclipped"):
        return clip.subclipped(start_t, end_t)
    if hasattr(clip, "time_slice"):
        return clip.time_slice(start_t, end_t)
    return clip

def _clip_set_duration(clip, duration: float):
    if hasattr(clip, "set_duration"):
        return clip.set_duration(duration)
    if hasattr(clip, "with_duration"):
        return clip.with_duration(duration)
    return clip

def _clip_set_position(clip, pos):
    if hasattr(clip, "set_position"):
        return clip.set_position(pos)
    if hasattr(clip, "with_position"):
        return clip.with_position(pos)
    return clip

def _clip_set_start(clip, t: float):
    if hasattr(clip, "set_start"):
        return clip.set_start(t)
    if hasattr(clip, "with_start"):
        return clip.with_start(t)
    return clip

def _clip_set_audio(clip, audio):
    if hasattr(clip, "set_audio"):
        return clip.set_audio(audio)
    if hasattr(clip, "with_audio"):
        return clip.with_audio(audio)
    return clip

def _clip_resize(clip, height: int = None, newsize=None, size_fn=None):
    """Resize via fx(resize, ...) if available, else use method-based resize with v1/v2 compatibility."""
    # Prefer fx(resize) if available (supports size function)
    if resize is not None:
        if size_fn is not None:
            return clip.fx(resize, size_fn)
        if newsize is not None:
            return clip.fx(resize, newsize=newsize)
        if height is not None:
            return clip.fx(resize, height=height)
    # Method-based fallbacks
    if size_fn is not None:
        if hasattr(clip, "resize"):
            try:
                return clip.resize(size_fn)
            except Exception:
                pass
        if hasattr(clip, "resized"):
            try:
                return clip.resized(size_fn)
            except Exception:
                pass
        return clip
    if newsize is not None:
        if hasattr(clip, "resize"):
            try:
                return clip.resize(newsize)
            except Exception:
                pass
        if hasattr(clip, "resized"):
            try:
                return clip.resized(newsize)
            except Exception:
                pass
    if height is not None:
        if hasattr(clip, "resize"):
            try:
                return clip.resize(height=height)
            except Exception:
                pass
        if hasattr(clip, "resized"):
            try:
                return clip.resized(height=height)
            except Exception:
                pass
    return clip


def _ff_escape_path(path: str) -> str:
    """Escape path for ffmpeg filter arguments (Windows-safe)."""
    p = path.replace("\\", "/")
    # escape ':' for drive letters and any other occurrences
    p = p.replace(":", r"\:")
    return p


def _clip_set_mask(clip, mask_clip):
    """Attach mask to clip across MoviePy v1/v2 APIs."""
    if hasattr(clip, "set_mask"):
        return clip.set_mask(mask_clip)
    if hasattr(clip, "with_mask"):
        return clip.with_mask(mask_clip)
    # Last resort: assign attribute directly
    try:
        clip.mask = mask_clip
    except Exception:
        pass
    return clip


# Configure ImageMagick (same path as in scripts/video_maker.py)
_IM_PATH = r"C:\\Program Files\\ImageMagick-6.9.13-26-portable-Q16-x64\\convert.exe"
try:
    if change_settings is not None:
        change_settings({  # type: ignore[misc]
            "IMAGEMAGICK_BINARY": _IM_PATH
        })
    else:
        # Fall back to environment variable for MoviePy >=2.0
        os.environ.setdefault("IMAGEMAGICK_BINARY", _IM_PATH)
except Exception:
    # As a last resort, keep env var set
    os.environ.setdefault("IMAGEMAGICK_BINARY", _IM_PATH)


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
    # Special-case spaces: bbox often collapses to zero; use advance width
    if word == " ":
        try:
            w = int(round(font.getlength(" ")))
        except Exception:
            # Fallback: measure difference between 'a a' and 'aa'
            try:
                w = int(round((font.getbbox("a a", stroke_width=stroke)[2]
                                - font.getbbox("aa", stroke_width=stroke)[2])))
            except Exception:
                w = max(1, size // 3)
        hb = font.getbbox("A", stroke_width=stroke)
        h = hb[3] - hb[1] + stroke * 2
        return max(1, w), max(1, h)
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
        audio_clip = _clip_subclip(audio_clip, 0, a_dur)
    # Дефолт: animated
    subtitle_mode = (subtitle_mode or "animated")

    # Background videos
    vids = [f for f in os.listdir(background_dir) if f.lower().endswith((".mp4", ".avi", ".mov"))]
    if not vids:
        raise FileNotFoundError(f"No videos found in '{background_dir}'")
    # Choose up to 3 clips to create variety
    from random import sample

    chosen = sample(vids, min(3, len(vids)))
    clips = []
    for v in chosen:
        c = VideoFileClip(os.path.join(background_dir, v)).without_audio()
        clips.append(c)
    base_sum = sum(c.duration for c in clips)
    loops = int(a_dur / max(base_sum, 0.001)) + 1
    bg = _clip_subclip(concatenate_videoclips(clips * loops), 0, a_dur)
    # Light, low-cost uniqueness on background
    try:
        try:
            from moviepy.video.fx.mirror_x import mirror_x as _mirror_x  # type: ignore
        except Exception:
            from moviepy import mirror_x as _mirror_x  # type: ignore
        try:
            from moviepy.video.fx.crop import crop as _crop  # type: ignore
        except Exception:
            from moviepy import crop as _crop  # type: ignore
        if mirror_bg:
            bg = bg.fx(_mirror_x)
        zb = max(1.0, float(zoom_bg))
        if zb > 1.0:
            tgt_w = int(1280 * zb)
            tgt_h = int(720 * zb)
            bg = _clip_resize(bg, newsize=(tgt_w, tgt_h))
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
                            tiled = _clip_subclip(_concat_a([bg_a] * max(1, rep)), 0, a_dur)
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

    # Always enable overlay effect for final video (user request)
    disable_overlay = False

    # Subtitles
    ass_path = None
    t_subs_start = time.time()
    if subtitle_mode == "animated":
        # Вернуть анимированные сабы (MoviePy) — используем word-level данные и SubtitlesClip
        subs_data = generate_subtitles(audio_path, model_size="small", device_preference="cuda")
        try:
            if not quiet:
                print(f"[subs] packs={len(subs_data)}")
        except Exception:
            pass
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
        fs = 76
        # Use full font file path to enforce per-variant font selection
        font = font_path
        sw, stroke_c = 2, "black"
        hl_color = highlight_color
        # Use actual background size to avoid off-screen positioning
        try:
            canvas_w, canvas_h = int(getattr(bg, "w", 1280) or 1280), int(getattr(bg, "h", 720) or 720)
        except Exception:
            canvas_w, canvas_h = 1280, 720
        max_w, line_h = int(canvas_w * 0.90), int(fs * 1.35)
        pad_x, pad_y = 18, 12
        min_scale = 0.96

        space_w, _ = measure_word(" ", font_path, fs, sw)

        def _make_word_clip(text_word: str):
            # Prefer TextClip for native vector text rendering
            try:
                return TextClip(
                    text_word,
                    font=font,
                    fontsize=fs,
                    color="white",
                    stroke_color=stroke_c,
                    stroke_width=sw,
                    method="label",
                )
            except Exception:
                # Fallback: PIL rasterization
                try:
                    font_obj = _font_cache.get((font_path, fs, sw)) or ImageFont.truetype(font_path, fs)
                except Exception:
                    font_obj = ImageFont.truetype(font_path, fs)
                    _font_cache[(font_path, fs, sw)] = font_obj
                bbox = font_obj.getbbox(text_word, stroke_width=sw)
                w = max(2, bbox[2] - bbox[0] + sw * 2)
                h = max(2, bbox[3] - bbox[1] + sw * 2)
                img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                draw = ImageDraw.Draw(img)
                try:
                    draw.text((sw, sw), text_word, font=font_obj, fill=(255, 255, 255, 255), stroke_width=sw, stroke_fill=(0, 0, 0, 255))
                except Exception:
                    draw.text((sw, sw), text_word, font=font_obj, fill=(255, 255, 255, 255))
                arr = np.array(img)
                if arr.shape[-1] == 4:
                    rgb = arr[:, :, :3]
                    alpha = arr[:, :, 3]
                    mask = ImageClip(alpha / 255.0, is_mask=True)
                    return _clip_set_mask(ImageClip(rgb), mask)
                return ImageClip(arr)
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

        # compute total block height to align to bottom with margin (lines already laid out above)
        tmp_lines, tmp_cur = [], []
        for wtmp in words:
            ttest = sum(measure_word(t, font_path, fs, sw)[0] for t in tmp_cur + [wtmp]) + space_w * len(tmp_cur)
            if ttest > max_w:
                tmp_lines.append(tmp_cur)
                tmp_cur = [wtmp]
            else:
                tmp_cur.append(wtmp)
        if tmp_cur:
            tmp_lines.append(tmp_cur)
        total_h = int(len(tmp_lines) * line_h)
        start_y = max(0, int((canvas_h - total_h) / 2))

        # Build word TextClips using the same renderer as width source (ImageMagick)
        def _word_clip(text_word: str):
            key = (font, fs, sw, text_word)
            base = text_cache.get(key)
            if base is None:
                try:
                    base = TextClip(
                        text_word,
                        font=font,
                        fontsize=fs,
                        color="white",
                        stroke_color=stroke_c,
                        stroke_width=sw,
                        method="label",
                    )
                except Exception:
                    # As a last resort, draw via PIL (rare on systems without IM)
                    try:
                        font_obj = _font_cache.get((font_path, fs, sw)) or ImageFont.truetype(font_path, fs)
                        _font_cache[(font_path, fs, sw)] = font_obj
                    except Exception:
                        font_obj = ImageFont.load_default()
                    bb = font_obj.getbbox(text_word, stroke_width=sw)
                    w = max(2, bb[2] - bb[0] + sw * 2)
                    h = max(2, bb[3] - bb[1] + sw * 2)
                    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                    draw = ImageDraw.Draw(img)
                    try:
                        draw.text((sw, sw), text_word, font=font_obj, fill=(255, 255, 255, 255), stroke_width=sw, stroke_fill=(0, 0, 0, 255))
                    except Exception:
                        draw.text((sw, sw), text_word, font=font_obj, fill=(255, 255, 255, 255))
                    arr = np.array(img)
                    if arr.shape[-1] == 4:
                        rgb = arr[:, :, :3]
                        alpha = arr[:, :, 3]
                        base = _clip_set_mask(ImageClip(rgb), ImageClip(alpha / 255.0, is_mask=True))
                    else:
                        base = ImageClip(arr)
                text_cache[key] = base
            return base

        def _space_width() -> int:
            try:
                aa = _word_clip("aa")
                a_a = _word_clip("a a")
                w = int(getattr(a_a, "w", 0) or 0) - int(getattr(aa, "w", 0) or 0)
                return max(1, w)
            except Exception:
                w, _h = measure_word(" ", font_path, fs, sw)
                return max(1, int(w))

        space_w_im = _space_width()

        # Prepare layers: rectangles per-word timed by word, and text per-word across segment
        seg_dur = max(0.05, float(seg_e) - float(seg_s))
        rects: list = []
        text_layers: list = []
        gidx2 = 0
        y_line = start_y
        for ln in tmp_lines:
            # Precompute word clips with safe padding and their dimensions
            widths: list[int] = []
            heights: list[int] = []
            clips_line: list = []
            for wtxt in ln:
                wc_base = _word_clip(wtxt)
                ww = int(getattr(wc_base, "w", 0) or 0)
                # Build a PIL-rendered word inside a canvas of exact IM width 'ww' with extra bottom padding
                try:
                    font_obj = _font_cache.get((font_path, fs, sw)) or ImageFont.truetype(font_path, fs)
                    _font_cache[(font_path, fs, sw)] = font_obj
                except Exception:
                    font_obj = ImageFont.load_default()
                bb = font_obj.getbbox(wtxt, stroke_width=sw)
                pil_w = max(1, bb[2] - bb[0])
                pil_h = max(1, bb[3] - bb[1])
                pad_top_extra = 3
                pad_bottom_extra = 12
                img_w = max(2, ww)
                img_h = max(2, pil_h + pad_top_extra + pad_bottom_extra)
                img = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
                draw = ImageDraw.Draw(img)
                # Center horizontally inside 'ww', compensate bbox origin
                gx = int((img_w - pil_w) / 2 - bb[0])
                gy = int(pad_top_extra - bb[1])
                try:
                    draw.text((gx, gy), wtxt, font=font_obj, fill=(255, 255, 255, 255), stroke_width=sw, stroke_fill=(0, 0, 0, 255))
                except Exception:
                    draw.text((gx, gy), wtxt, font=font_obj, fill=(255, 255, 255, 255))
                arr = np.array(img)
                if arr.shape[-1] == 4:
                    rgb = arr[:, :, :3]
                    alpha = arr[:, :, 3]
                    wc = _clip_set_mask(ImageClip(rgb), ImageClip(alpha / 255.0, is_mask=True))
                else:
                    wc = ImageClip(arr)
                hh = img_h
                widths.append(ww)
                heights.append(hh)
                clips_line.append(wc)
            line_w = sum(widths) + space_w_im * max(0, len(widths) - 1)
            x_cursor = int((canvas_w - line_w) / 2)
            line_hh_max = max(heights) if heights else 0
            # Use common top for the whole line to keep baseline stable across words
            text_y_common = int(y_line + max(0, (line_h - line_hh_max) / 2) - 1)
            # place words and rectangles
            for idx_w, wtxt in enumerate(ln):
                wc = clips_line[idx_w]
                ww = widths[idx_w]
                hh = heights[idx_w]
                # timing for this word
                rel_s2, rel_e2 = w_times[gidx2]
                dur2 = max(0.05, float(rel_e2) - float(rel_s2))
                # rectangle under the word (center anchored)
                pad_left = 9
                pad_right = 9
                bw = int(ww + pad_left + pad_right)
                bh = int(hh + 16)
                radius2 = int(bh * 0.30)
                img_bg2 = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
                drb2 = ImageDraw.Draw(img_bg2)
                r, g, b = hl_color
                drb2.rounded_rectangle((0, 0, bw, bh), radius=radius2, fill=(r, g, b, 168))
                arr_bg2 = np.array(img_bg2)
                if arr_bg2.shape[-1] == 4:
                    rgb2 = arr_bg2[:, :, :3]
                    a2 = arr_bg2[:, :, 3]
                    rect = _clip_set_mask(ImageClip(rgb2), ImageClip(a2 / 255.0, is_mask=True))
                else:
                    rect = ImageClip(arr_bg2)
                left_x = int((x_cursor + ww / 2) - (bw / 2) - 5)
                top_y = int(text_y_common - 8)
                rect = _clip_set_position(rect, (left_x, top_y))
                rect = _clip_set_start(rect, float(seg_s) + float(rel_s2))
                rect = _clip_set_duration(rect, dur2)
                rects.append(rect)
                # word text layer (visible through the entire segment) at common baseline
                txt_inst = wc
                txt_inst = _clip_set_position(txt_inst, (x_cursor, text_y_common))
                txt_inst = _clip_set_start(txt_inst, float(seg_s))
                txt_inst = _clip_set_duration(txt_inst, seg_dur)
                text_layers.append(txt_inst)
                # advance cursor
                x_cursor += ww + space_w_im
                gidx2 += 1
            y_line += line_h
        return rects + text_layers

    def _create_subtitles_clip(subs_data_local, make_textclip_fn, duration_val):
        try:
            # Try to detect the proper keyword name for the factory
            try:
                sig = inspect.signature(SubtitlesClip)
            except Exception:
                try:
                    sig = inspect.signature(SubtitlesClip.__init__)  # type: ignore
                except Exception:
                    sig = None
            subtitles_local = None
            if sig is not None:
                names = set(sig.parameters.keys())
                if "make_textclip" in names:
                    subtitles_local = SubtitlesClip(subs_data_local, make_textclip=make_textclip_fn)
                elif "textclip" in names:
                    subtitles_local = SubtitlesClip(subs_data_local, textclip=make_textclip_fn)  # type: ignore
                else:
                    # last resort: force via kwargs, some versions still accept it
                    subtitles_local = SubtitlesClip(subs_data_local, **{"make_textclip": make_textclip_fn})
            else:
                subtitles_local = SubtitlesClip(subs_data_local, make_textclip=make_textclip_fn)
            subtitles_local = _clip_set_position(subtitles_local, ("center", "center"))
            subtitles_local = _clip_set_duration(subtitles_local, duration_val)
            return subtitles_local
        except Exception:
            # Manual fallback: compose each pack
            layers = []
            for pack in subs_data_local:
                try:
                    sc = make_textclip_fn(pack)
                    sc = _clip_set_position(sc, ("center", "center"))
                    layers.append(sc)
                except Exception:
                    pass
            comp = CompositeVideoClip(layers) if layers else None
            if comp is not None:
                comp = _clip_set_duration(comp, duration_val)
            return comp

    if subtitle_mode == "animated":
        # Always build layers manually to avoid timing double-shifts
        subtitle_layers = []
        fallback_layers = 0
        for pack in subs_data:
            try:
                # subs_data items are ((start,end), data_pack)
                data_pack = pack[1] if isinstance(pack, (list, tuple)) and len(pack) == 2 else pack
                sc = factory(data_pack)
                # factory may return a single clip or a list of clips (text + rects)
                if isinstance(sc, list):
                    subtitle_layers.extend(sc)
                else:
                    sc = _clip_set_position(sc, ("center", "center"))
                    subtitle_layers.append(sc)
            except Exception as e:
                # Fallback: render whole group line via PIL (robust across MoviePy versions)
                try:
                    subtitle_text, _words, _rel_t, seg_s, seg_e = data_pack if isinstance(data_pack, (list, tuple)) else (str(data_pack), [], [], 0.0, 0.0)
                    fs2 = 60
                    try:
                        font_obj2 = ImageFont.truetype(font_path, fs2)
                    except Exception:
                        font_obj2 = ImageFont.load_default()
                    # Measure text block
                    lines2 = [str(subtitle_text)]
                    w2, h2 = 0, 0
                    for ln2 in lines2:
                        bbox2 = font_obj2.getbbox(ln2)
                        w2 = max(w2, bbox2[2] - bbox2[0])
                        h2 += (bbox2[3] - bbox2[1]) + 10
                    w2 = max(4, int(w2 + 24))
                    h2 = max(4, int(h2 + 24))
                    img2 = Image.new("RGBA", (w2, h2), (0, 0, 0, 0))
                    dr2 = ImageDraw.Draw(img2)
                    y2 = 12
                    for ln2 in lines2:
                        try:
                            dr2.text((12, y2), ln2, font=font_obj2, fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
                        except Exception:
                            dr2.text((12, y2), ln2, font=font_obj2, fill=(255, 255, 255, 255))
                        y2 += font_obj2.size + 10
                    arr2 = np.array(img2)
                    dur_local = max(0.05, float(seg_e) - float(seg_s))
                    if arr2.shape[-1] == 4:
                        rgb2 = arr2[:, :, :3]
                        a2 = arr2[:, :, 3].astype("float32") / 255.0
                        h2_l, w2_l = a2.shape
                        # Base white text fully visible
                        base_mask = ImageClip(a2, is_mask=True)
                        base_white = _clip_set_mask(ImageClip(rgb2), base_mask)
                        # Karaoke colored overlay mask (left->right over per-word timings)
                        words_list = list(_words) if _words else []
                        times_list = list(_rel_t) if _rel_t else []
                        # approximate widths for timing->pixels mapping
                        total_w = 0
                        widths = []
                        for wtxt in words_list:
                            bb = font_obj2.getbbox(wtxt)
                            ww = max(1, (bb[2] - bb[0]) + (pad // 2))
                            widths.append(ww)
                            total_w += ww
                        scale = (w2_l / float(total_w)) if total_w > 0 else 1.0
                        widths_scaled = [int(round(w * scale)) for w in widths]
                        def _mask_frame(t):
                            tl = max(0.0, min(dur_local, t))
                            reveal = 0
                            if words_list and times_list and len(times_list) == len(words_list):
                                acc = 0
                                for (wi, (ws, we)) in enumerate(times_list):
                                    ws0 = max(0.0, float(ws))
                                    we0 = max(ws0, float(we))
                                    seg_len = max(1e-6, we0 - ws0)
                                    if tl >= we0:
                                        acc += widths_scaled[wi]
                                    elif tl <= ws0:
                                        break
                                    else:
                                        frac = (tl - ws0) / seg_len
                                        acc += int(round(widths_scaled[wi] * max(0.0, min(1.0, frac))))
                                        break
                                reveal = max(0, min(w2_l, acc))
                            else:
                                reveal = int(round(w2_l * (tl / dur_local)))
                            m = np.zeros((h2_l, w2_l), dtype="float32")
                            if reveal > 0:
                                m[:, :reveal] = 1.0
                            # modulate by original alpha to follow glyphs
                            return (m * a2).astype("float32")
                        try:
                            MaskClipClass = _MPVideoClip.VideoClip  # type: ignore[attr-defined]
                        except Exception:
                            MaskClipClass = _MPVideoClip  # type: ignore
                        dyn_mask = MaskClipClass(make_frame=_mask_frame, ismask=True)
                        dyn_mask = _clip_set_duration(dyn_mask, dur_local)
                        # Colored overlay (highlight color)
                        r_h, g_h, b_h = highlight_color
                        color_img = np.zeros_like(rgb2)
                        color_img[:, :, 0] = r_h
                        color_img[:, :, 1] = g_h
                        color_img[:, :, 2] = b_h
                        colored = _clip_set_mask(ImageClip(color_img), dyn_mask)
                        # Position and timing
                        base_white = _clip_set_position(base_white, ("center", "center"))
                        base_white = _clip_set_start(base_white, float(seg_s))
                        base_white = _clip_set_duration(base_white, dur_local)
                        colored = _clip_set_position(colored, ("center", "center"))
                        colored = _clip_set_start(colored, float(seg_s))
                        colored = _clip_set_duration(colored, dur_local)
                        sc = CompositeVideoClip([base_white, colored])
                    else:
                        sc = ImageClip(arr2)
                        sc = _clip_set_start(sc, float(seg_s))
                        sc = _clip_set_duration(sc, dur_local)
                    # place near bottom with margin similar to main factory
                    try:
                        sc = _clip_set_position(sc, ("center", max(0, 720 - 64 - int(h2_l if 'h2_l' in locals() else h2))))
                    except Exception:
                        sc = _clip_set_position(sc, ("center", "center"))
                    subtitle_layers.append(sc)
                    fallback_layers += 1
                except Exception:
                    if not quiet:
                        try:
                            print(f"[subs] factory error: {type(e).__name__}: {e}")
                        except Exception:
                            pass
                    continue
        try:
            if not quiet:
                print(f"[subs] layers={len(subtitle_layers)} (fallback={fallback_layers})")
        except Exception:
            pass
        if len(subtitle_layers) > 0:
            final = CompositeVideoClip([_clip_set_audio(bg, audio_clip)] + subtitle_layers)
            final = _clip_set_duration(final, a_dur)
        else:
            # No subtitle layers created → рендер без субтитров (никакого ASS)
            if not quiet:
                try:
                    print("[subs] no layers; proceeding without subtitles")
                except Exception:
                    pass
            final = CompositeVideoClip([_clip_set_audio(bg, audio_clip)])
    else:
        # no subtitles; effect later via ffmpeg
        final = CompositeVideoClip([_clip_set_audio(bg, audio_clip)])
    # Ensure exact 720p with even width (1280x720) when using MoviePy path
    base_path = None
    if final is not None:
        # keep native size; scaling to 720p happens later in ffmpeg overlay for speed
        final = _clip_set_duration(final, a_dur)
        # Write base video (with audio and animated subs if any) to a temp file for later effect overlay
        base_path = os.path.join(project_dir or os.path.dirname(output_path), "base_no_effect.mp4")
        try:
            # Lightweight progress output
            if not quiet:
                print("Writing base video …")
            try:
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
            except TypeError:
                # MoviePy v2: no 'verbose' kw (and possibly no 'logger')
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
    eff_ops_gpu = "format=nv12,hwupload_cuda,scale_cuda=%d:%d:interp_algo=bilinear:force_original_aspect_ratio=increase,setsar=1,crop=1280:720" % (zwe_w, zwe_h)
    if mirror_eff:
        eff_ops_gpu = "hflip," + eff_ops_gpu
    # remove heavy lutyuv and keep simple path for speed
    eff_ops_gpu += ",hwdownload,format=nv12"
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
    # keep chain simple for speed; minimal color ops
    eq_chain2 = f"null"
    gpu_chain_end = "format=yuv420p"
    gpu_filter_complex = (
        f"[1:v]{base_ops_gpu}[base];"
        f"[0:v]{eff_ops_gpu}[eff];"
        f"[base]format=yuv444p[ba4];[eff]format=yuv444p[ef4];"
        f"[ba4][ef4]blend=c0_expr='(1-{op_str})*A+{op_str}*if(gt(B,A),B,A)':c1_expr='A':c2_expr='A':shortest=1,{gpu_chain_end}[v]"
    )
    base_ops_cpu = "scale=1280:720:flags=fast_bilinear:force_original_aspect_ratio=increase,setsar=1,crop=1280:720,format=yuv420p"
    eff_ops_cpu = "scale=%d:%d:flags=fast_bilinear:force_original_aspect_ratio=increase,setsar=1,crop=1280:720,format=yuv420p" % (zwe_w, zwe_h)
    if mirror_eff:
        eff_ops_cpu = "hflip," + eff_ops_cpu
    cpu_chain_end = "format=yuv420p,fade=t=in:st=0:d=2"
    cpu_filter_complex = (
        f"[1:v]{base_ops_cpu}[base];"
        f"[0:v]{eff_ops_cpu}[eff];"
        f"[base]format=yuv444p[ba4c];[eff]format=yuv444p[ef4c];"
        f"[ba4c][ef4c]blend=c0_expr='(1-{op_str})*A+{op_str}*if(gt(B,A),B,A)':c1_expr='A':c2_expr='A':shortest=1,{cpu_chain_end}[v]"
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
                "-rc-lookahead", "10", "-spatial_aq", "0", "-temporal_aq", "0", "-aq-strength", "4",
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
                "-rc-lookahead", "10", "-spatial_aq", "0", "-temporal_aq", "0", "-aq-strength", "4",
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


