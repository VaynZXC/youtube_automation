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
from ytstory.status import get_stage, set_stage, read_info, write_info  # type: ignore
from ytstory.tts import load_tts_model, synthesize_chunks, write_wav  # type: ignore
import numpy as np
import soundfile as sf
from src.ytstory import llm as local_llm  # type: ignore
from ytstory.story import extract_thumbnail_scene_sentences  # type: ignore
import random
import colorsys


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


def _variant_dir(project_dir: str, idx: int) -> str:
    return os.path.join(project_dir, f"v{idx:02d}")


def _variant_video_path(project_dir: str, idx: int) -> str:
    return os.path.join(_variant_dir(project_dir, idx), "video.mp4")


def _read_channels_list(project_root: str) -> list[str]:
    """Read channel names from channels/channels.txt (one per line)."""
    ch_file = os.path.join(project_root, "channels", "channels.txt")
    names: list[str] = []
    try:
        with open(ch_file, "r", encoding="utf-8") as f:
            for raw in f:
                name = raw.strip()
                if name:
                    names.append(name)
    except Exception:
        pass
    # de-duplicate preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for n in names:
        if n not in seen:
            seen.add(n)
            uniq.append(n)
    return uniq


from typing import Optional, Tuple


def _craft_intro_text_en(story_text: str, topic: str, channel_name: str) -> str:
    """Create a short conversational English intro tailored to the story and channel.

    Returns a single line (1–2 sentences, ~18–30 words) in first person.
    """
    try:
        # Use local LLM to craft a human-sounding intro
        prompt_sys = (
            "You write a natural spoken intro for a YouTube story video in English. "
            "Return ONE line (1–2 short sentences, 18–30 words). "
            "Style: first-person, conversational, concise, no greetings like 'Welcome back', no hashtags, no emojis, no links. "
            "Briefly hint the core situation from the story. End with: 'This story is narrated especially for {channel}'. "
            "Do not include quotes or brackets."
        ).replace("{channel}", channel_name)
        prompt_user = (
            f"Topic: {topic or 'Untitled'}\n"
            f"Story (excerpt):\n{(story_text or '')[:1200]}\n\n"
            "Write the intro now."
        )
        out = local_llm.chat(
            messages=[
                {"role": "system", "content": prompt_sys},
                {"role": "user", "content": prompt_user},
            ],
            model="llama3.2:3b",
            temperature=0.7,
            num_predict=96,
            options={"num_ctx": 1536},
        )
        text = (out or "").strip().replace("\n", " ")
        # Normalize spaces and quotes
        text = " ".join(text.split())
        text = text.replace("“", '"').replace("”", '"').replace("’", "'")
        # Ensure channel mention is present exactly
        suffix = f"This story is narrated especially for {channel_name}."
        low = text.lower()
        # Case 1: phrase present but channel missing → fix tail
        if "this story is narrated especially for" in low and channel_name.lower() not in low:
            import re as _re
            text = _re.sub(r"(?i)this story is narrated especially for\b[\s\W]*$", suffix, text).strip()
        # Case 2: no phrase → append suffix (with punctuation)
        if "this story is narrated especially for" not in text.lower():
            end = "" if text.endswith(('.', '!', '?')) else "."
            text = f"{text}{end} {suffix}"
        # Safety clamp length
        words = text.split()
        if len(words) > 40:
            text = " ".join(words[:40])
            if not text.endswith(('.', '!', '?')):
                text += "."
            # ensure suffix remains if truncated
            if "this story is narrated especially for" not in text.lower():
                text += f" {suffix}"
        return text
    except Exception:
        # Fallback template
        base = topic or "a story I need to tell"
        return f"This is a story about {base.lower()}. This story is narrated especially for {channel_name}."


def _synthesize_intro_en(tts_model, text: str, speaker_wav: Optional[str]) -> Tuple[np.ndarray, int]:
    """Synthesize English intro text with XTTS voice cloning."""
    audio, sr = synthesize_chunks(
        tts=tts_model,
        chunks=[text],
        language="en",
        speaker_wav=speaker_wav,
        silence_ms=0,
        segments_dir=None,
        speaker=None,
    )
    return audio, sr


def needs_render(project_dir: str, variants: int) -> bool:
    """Render is needed if story.wav exists and not all channels have a variant.

    The target number of videos per project equals the number of channels
    listed in channels/channels.txt. We ignore the 'variants' arg here.
    """
    audio_path = os.path.join(project_dir, "story.wav")
    if not os.path.isfile(audio_path):
        return False
    target_channels = _read_channels_list(PROJECT_ROOT)
    if not target_channels:
        return False
    # Count existing unique channels for this project
    existing: set[str] = set()
    try:
        for name in os.listdir(project_dir):
            vpath = os.path.join(project_dir, name)
            if not os.path.isdir(vpath):
                continue
            if not name.lower().startswith("v"):
                continue
            info = read_info(vpath)
            ch = (info.get("channel") or "").strip()
            if ch:
                existing.add(ch)
    except Exception:
        pass
    # Consider target reached only when every channel has exactly one produced video
    # If any unexpected extra videos exist without a channel tag, we still compare counts strictly.
    return len(existing) < len(target_channels)


def _read_effect_opacity_ranges(project_root: str) -> dict[str, tuple[float, float]]:
    path = os.path.join(project_root, "assets", "effects", "attribution.txt")
    result: dict[str, tuple[float, float]] = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = [p.strip() for p in line.split("|")]
                if len(parts) != 2:
                    continue
                fname, rng = parts[0], parts[1].replace("%", "")
                if "-" not in rng:
                    continue
                a, b = [p.strip() for p in rng.split("-", 1)]
                try:
                    va, vb = float(a), float(b)
                except Exception:
                    continue
                if va > 1.0 or vb > 1.0:
                    va /= 100.0
                    vb /= 100.0
                lo = max(0.0, min(1.0, min(va, vb)))
                hi = max(0.0, min(1.0, max(va, vb)))
                if lo <= hi and fname:
                    result[fname] = (lo, hi)
    except Exception:
        pass
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Queue worker: Render (root-level)")
    ap.add_argument("--base", default=os.path.join(PROJECT_ROOT, "final"))
    ap.add_argument("--background", default=os.path.join(PROJECT_ROOT, "assets", "videos", "walking"))
    ap.add_argument("--effect", default=os.path.join(PROJECT_ROOT, "assets", "effects", "vintage.mp4"))
    ap.add_argument("--font", default=os.path.join(PROJECT_ROOT, "assets", "fonts", "Impact.ttf"))
    ap.add_argument("--mode", default="animated", choices=["animated"], help="Subtitle mode (fixed to animated)")
    ap.add_argument("--color", default="#8000E4")
    ap.add_argument("--poll", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_duration", type=float, default=None)
    ap.add_argument("--quiet", action="store_true", help="Hide ffmpeg/misc logs; show only header and progress bar")
    ap.add_argument("--variants", type=int, default=10, help="How many variants per project to render")
    ap.add_argument("--force", action="store_true", help="Rebuild variants even if video exists")
    args = ap.parse_args()
    # Detect TTS activity lock to decide filters path
    tts_lock = os.path.join(PROJECT_ROOT, "final", "_tts_active.lock")

    processed = 0
    hl = parse_color(args.color)

    while args.limit is None or processed < args.limit:
        found_any = False
        for proj in list_projects(args.base):
            if needs_render(proj, args.variants):
                found_any = True
                audio_path = os.path.join(proj, "story.wav")
                proj_name = os.path.basename(proj)
                meta_root = read_info(proj)
                # Build pools
                # Backgrounds: subdirectories of assets/videos/walking containing any video files
                videos_root = os.path.join(PROJECT_ROOT, "assets", "videos", "walking")
                bg_dirs: list[str] = []
                try:
                    for d in sorted(os.listdir(videos_root)):
                        full = os.path.join(videos_root, d)
                        if os.path.isdir(full):
                            try:
                                has_vid = any(name.lower().endswith((".mp4", ".mov", ".avi")) for name in os.listdir(full))
                            except Exception:
                                has_vid = False
                            if has_vid:
                                bg_dirs.append(os.path.join("assets", "videos", "walking", d))
                except Exception:
                    pass
                if not bg_dirs:
                    bg_dirs = [os.path.relpath(args.background, PROJECT_ROOT)] if os.path.isdir(args.background) else [os.path.join("assets", "videos", "walking")]

                effects_dir = os.path.join(PROJECT_ROOT, "assets", "effects")
                eff_files: list[str] = []
                try:
                    eff_files = [os.path.join("assets", "effects", f) for f in sorted(os.listdir(effects_dir)) if f.lower().endswith((".mp4", ".mov", ".avi"))]
                except Exception:
                    pass
                if not eff_files:
                    eff_files = [os.path.relpath(args.effect, PROJECT_ROOT)] if os.path.isfile(args.effect) else [os.path.join("assets", "effects", "vintage.mp4")]

                fonts_dir = os.path.join(PROJECT_ROOT, "assets", "fonts")
                font_files: list[str] = []
                try:
                    font_files = [os.path.join("assets", "fonts", f) for f in sorted(os.listdir(fonts_dir)) if f.lower().endswith((".ttf", ".otf"))]
                except Exception:
                    pass
                if not font_files:
                    font_files = [os.path.relpath(args.font, PROJECT_ROOT)] if os.path.isfile(args.font) else [os.path.join("assets", "fonts", "Impact.ttf")]

                # Channels pool (unique per project)
                ch_names = _read_channels_list(PROJECT_ROOT)
                if not ch_names:
                    ch_names = ["ToriStory"]
                # Deterministic mapping: channel -> fixed variant index (1-based) by its order in channels.txt
                ch_pos = {nm: (i + 1) for i, nm in enumerate(ch_names)}

                # Determine which channels are already produced for this project
                existing_ch: set[str] = set()
                try:
                    for name in os.listdir(proj):
                        vpath = os.path.join(proj, name)
                        if not os.path.isdir(vpath):
                            continue
                        if not name.lower().startswith("v"):
                            continue
                        info = read_info(vpath)
                        ch = (info.get("channel") or "").strip()
                        if ch:
                            existing_ch.add(ch)
                except Exception:
                    existing_ch = set()
                ch_remaining = [c for c in ch_names if c not in existing_ch]

                # Effect opacity ranges
                eff_opacity_ranges = _read_effect_opacity_ranges(PROJECT_ROOT)

                def _rand_color_hex() -> str:
                    for _ in range(16):
                        h = random.random()
                        s = random.uniform(0.72, 0.96)
                        v = random.uniform(0.58, 0.78)
                        r, g, b = colorsys.hsv_to_rgb(h, s, v)
                        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                        if 0.30 <= lum <= 0.65:
                            return "#%02X%02X%02X" % (int(r * 255), int(g * 255), int(b * 255))
                    return "#8000E4"

                # Decide how many to create now: one per remaining channel, bounded by assets
                requested_variants = len(ch_remaining)
                max_unique = min(requested_variants, len(bg_dirs), len(eff_files))
                if max_unique < requested_variants:
                    print(
                        f"[render-worker] assets insufficient for {requested_variants} channel variants; reducing to {max_unique}."
                    )
                total_variants = max_unique

                # Preselect unique backgrounds and effects without repeats
                import random as _rnd
                bgs_unique = list(bg_dirs)
                eff_unique = list(eff_files)
                ch_unique = list(ch_remaining)
                _rnd.shuffle(bgs_unique)
                _rnd.shuffle(eff_unique)
                # keep channel order deterministic as in channels.txt (no shuffle)
                chosen_bgs = bgs_unique[:total_variants]
                chosen_effs = eff_unique[:total_variants]
                chosen_channels = ch_unique[:total_variants]

                # Unique colors list
                def _gen_unique_colors(n: int) -> list[str]:
                    colors: list[str] = []
                    seen: set[str] = set()
                    tries = 0
                    while len(colors) < n and tries < n * 50:
                        tries += 1
                        h = _rnd.random()
                        s = _rnd.uniform(0.72, 0.96)
                        v = _rnd.uniform(0.58, 0.78)
                        r, g, b = colorsys.hsv_to_rgb(h, s, v)
                        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                        if not (0.30 <= lum <= 0.65):
                            continue
                        hexv = "#%02X%02X%02X" % (int(r * 255), int(g * 255), int(b * 255))
                        if hexv not in seen:
                            seen.add(hexv)
                            colors.append(hexv)
                    # Fallback fill if needed
                    while len(colors) < n:
                        colors.append("#8000E4")
                    return colors

                chosen_colors = _gen_unique_colors(total_variants)

                # Prepare intro TTS model (load once)
                tts_model = None
                try:
                    tts_model, _device = load_tts_model("tts_models/multilingual/multi-dataset/xtts_v2", None)
                except Exception:
                    tts_model = None

                # Helper to allocate next free variant index
                used_slots: set[int] = set()
                def _next_free_index() -> int:
                    i = 1
                    while True:
                        if i not in used_slots and (not os.path.isfile(_variant_video_path(proj, i))):
                            used_slots.add(i)
                            return i
                        i += 1

                # Render variants: one per remaining channel with deterministic slot per channel
                for idx in range(total_variants):
                    ch_assigned = chosen_channels[idx]
                    vi = ch_pos.get(ch_assigned, idx + 1)
                    vdir = _variant_dir(proj, vi)
                    vout = os.path.join(vdir, "video.mp4")
                    os.makedirs(vdir, exist_ok=True)
                    # Acquire exclusive lock for this variant to avoid double work across workers
                    lock_path = os.path.join(vdir, "_render.lock")
                    got_lock = False
                    try:
                        try:
                            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                            with os.fdopen(fd, 'w') as lf:
                                lf.write(f"pid={os.getpid()}\nchannel={ch_assigned}\n")
                            got_lock = True
                        except FileExistsError:
                            # Someone else is rendering this variant
                            continue
                        # Skip if already rendered and not forced
                        if (not args.force) and os.path.isfile(vout):
                            continue
                        # From here we own the lock and will proceed
                        pass
                    except Exception:
                        # Lock acquisition path failed abnormally; skip this variant
                        continue
                    # Choose preselected unique background/effect and unique color
                    bg_rel = chosen_bgs[idx]
                    eff_rel = chosen_effs[idx]
                    font_rel = random.choice(font_files)
                    color_hex = chosen_colors[idx]
                    # FX flags
                    m_mirror_bg = (random.random() < 0.5)
                    m_mirror_eff = (random.random() < 0.35)
                    m_zoom_bg = round(random.uniform(1.02, 1.05), 3) if (random.random() < 0.7) else 1.0
                    m_zoom_eff = round(random.uniform(1.01, 1.04), 3) if (random.random() < 0.6) else 1.0
                    # Effect opacity from attribution ranges if available
                    eff_name = os.path.basename(eff_rel)
                    lo_hi = eff_opacity_ranges.get(eff_name)
                    if lo_hi:
                        opacity = random.uniform(lo_hi[0], lo_hi[1])
                    else:
                        opacity = 0.3
                    # Subtle contrast tweak
                    contrast = max(0.99, min(1.01, 1.0 + random.uniform(-0.01, 0.01)))
                    # Subtitle mode per variant: only animated as requested
                    v_mode = "animated"
                    # Background audio mix set to 20%
                    mix_ratio = 0.05

                    # Write variant visual meta for build_video to pick up
                    try:
                        write_info(vdir, {
                            "background": bg_rel,
                            "effect": eff_rel,
                            "font": font_rel,
                            "effect_color": color_hex,
                            "fx_mirror_bg": str(m_mirror_bg).lower(),
                            "fx_mirror_eff": str(m_mirror_eff).lower(),
                            "fx_zoom_bg": f"{m_zoom_bg}",
                            "fx_zoom_eff": f"{m_zoom_eff}",
                            "fx_effect_opacity": f"{opacity:.3f}",
                            "fx_contrast": f"{contrast:.3f}",
                            "channel": ch_assigned,
                        })
                    except Exception:
                        pass

                    # Generate unique per-variant metadata (title, scene, description, tags)
                    try:
                        # Load story text
                        story_txt = os.path.join(proj, "story.txt")
                        with open(story_txt, "r", encoding="utf-8") as f:
                            story_text = f.read()
                        # Channel base desc/tags
                        ch_name = (ch_assigned or meta_root.get("channel") or "ToriStory").strip()
                        ch_dir = os.path.join(PROJECT_ROOT, "channels", ch_name)
                        def _read_text(path: str) -> str:
                            try:
                                with open(path, "r", encoding="utf-8") as ff:
                                    return ff.read()
                            except Exception:
                                return ""
                        base_desc = _read_text(os.path.join(ch_dir, "description.txt")) or (
                            "Real-life dilemmas, anonymized and narrated. New uploads every day. "
                            "Names and details are changed. Opinions are for entertainment, not advice."
                        )
                        base_tags = _read_text(os.path.join(ch_dir, "tags.txt")) or (
                            "relationship stories, relationship advice, dating stories, marriage drama, breakup stories, "
                            "trust issues, red flags, boundaries, communication skills, family advice"
                        )
                        # Title (thumbnail hook) — enforce variation
                        hook_prompt = [
                            {
                                "role": "system",
                                "content": (
                                    "You write ultra-catchy short hooks for YouTube thumbnails. "
                                    "Return 1 line, 5-10 words, ALL CAPS. Include exactly one 1-3 word phrase to highlight, "
                                    "wrap it with [[H]] and [[/H]]. Avoid punctuation except apostrophes. English only."
                                ),
                            },
                            {
                                "role": "user",
                                "content": (
                                    f"Story topic: {(meta_root.get('topic') or 'Daily drama story')}\n\n"
                                    f"Write a different catchy hook variant #{vi} for this story."
                                ),
                            },
                        ]
                        hook_line = (local_llm.chat(hook_prompt, model="llama3.2:3b", temperature=0.75, num_predict=64, options={"num_ctx": 512}) or "").strip().replace("\n", " ")
                        # Extract highlight and normalize hook
                        hl_start = hook_line.find("[[H]]")
                        hl_end = hook_line.find("[[/H]]")
                        if hl_start != -1 and hl_end != -1 and hl_end > hl_start:
                            highlight = hook_line[hl_start + 5 : hl_end].strip()
                            hook_line = (hook_line[:hl_start] + highlight + hook_line[hl_end + 6 :]).strip()
                        # Thumbnail scene
                        scene_summary = extract_thumbnail_scene_sentences(story_text, model_name="llama3.2:3b", num_sentences=3)
                        # Description (variant)
                        desc_prompt_sys = (
                            "You rewrite YouTube video descriptions. Preserve the meaning, disclaimers, and any hashtags. "
                            "Make subtle synonym changes and optionally weave in 1–2 topical keywords from the provided story topic/hook. "
                            "Keep it in English, one short paragraph, no line breaks, no links or emojis."
                        )
                        desc_user = (
                            f"Base description:\n{base_desc}\n\n"
                            f"Story hook: {hook_line}\n\n"
                            f"Produce a slightly different variant #{vi}. Return ONLY one short paragraph (250–400 chars)."
                        )
                        video_description = (local_llm.chat([
                            {"role": "system", "content": desc_prompt_sys},
                            {"role": "user", "content": desc_user},
                        ], model="llama3.2:3b", temperature=0.7, num_predict=320, options={"num_ctx": 1024}) or "").strip().replace("\n", " ")
                        # Tags (variant)
                        tags_prompt_sys = (
                            "You rewrite YouTube TAGS (comma-separated). Keep them relevant, no hashtags (#). "
                            "Lightly shuffle/reorder and swap some phrases with close synonyms. Add 1–2 topical phrases based on the topic/hook. "
                            "Return a single comma-separated line, 10–18 tags total, max 500 characters."
                        )
                        tags_user = (
                            f"Base tags (comma-separated):\n{base_tags}\n\n"
                            f"Story hook: {hook_line}\n\n"
                            f"Return ONLY the comma-separated tag list. Make it a different variant #{vi}."
                        )
                        video_tags_raw = local_llm.chat([
                            {"role": "system", "content": tags_prompt_sys},
                            {"role": "user", "content": tags_user},
                        ], model="llama3.2:3b", temperature=0.65, num_predict=220, options={"num_ctx": 768}) or ""
                        parts = [p.strip() for p in video_tags_raw.split(",") if p.strip()]
                        seen_parts: set[str] = set()
                        norm_parts: list[str] = []
                        for p in parts:
                            key = p.lower()
                            if key not in seen_parts:
                                seen_parts.add(key)
                                norm_parts.append(p)
                            if len(norm_parts) >= 18:
                                break
                        video_tags = ", ".join(norm_parts[:18])

                        write_info(vdir, {
                            "video_title": hook_line,
                            "thumbnail_scene": scene_summary or "",
                            "video_description": video_description,
                            "video_tags": video_tags,
                        })
                    except Exception:
                        pass

                    # Header print
                    voice_cfg = meta_root.get("voice file") or meta_root.get("voice") or os.path.basename(audio_path)
                    print(
                        f"{proj_name} [{vi:02d}/{args.variants}]\nКанал: {ch_name}\nФон: {os.path.basename(bg_rel)}\nЭффект: {os.path.basename(eff_rel)}\nОзвучка: {os.path.basename(voice_cfg)}\nСубтитры: {v_mode}\nЦвет субтитров: {color_hex} | mix={mix_ratio:.3f}"
                    )

                    # Render variant
                    try:
                        set_stage(vdir, "render", "processing")
                    except Exception:
                        pass

                    # Prepare per-variant intro + story audio
                    audio_for_render = audio_path
                    intro_text_saved = None
                    try:
                        # Signal TTS activity (avoid GPU contention only during synthesis)
                        try:
                            open(tts_lock, "w").close()
                        except Exception:
                            pass
                        # Load main story audio
                        story_wav, story_sr = sf.read(audio_path, dtype="float32", always_2d=False)
                        story_mono = story_wav.astype(np.float32).flatten()
                        # Compose intro with same cloned voice
                        speaker_wav = None
                        try:
                            speaker_wav = meta_root.get("voice file") or None
                        except Exception:
                            speaker_wav = None
                        if tts_model is not None:
                            # Read full story text for better tailored intro
                            story_txt_path = os.path.join(proj, "story.txt")
                            try:
                                with open(story_txt_path, "r", encoding="utf-8") as _fp:
                                    story_text_full = _fp.read()
                            except Exception:
                                story_text_full = ""
                            intro_text = _craft_intro_text_en(story_text_full, (meta_root.get("topic") or ""), ch_name)
                            intro_audio, intro_sr = _synthesize_intro_en(tts_model, intro_text, speaker_wav)
                            # Resample guard: if different SR, skip concat fallback
                            if int(intro_sr) == int(story_sr) and intro_audio.size > 0:
                                gap = np.zeros(int(intro_sr * 0.35), dtype=np.float32)
                                merged = np.concatenate([intro_audio.flatten().astype(np.float32), gap, story_mono], dtype=np.float32)
                                audio_for_render = os.path.join(vdir, "story_with_intro.wav")
                                write_wav(audio_for_render, merged, int(story_sr))
                                intro_text_saved = intro_text
                                try:
                                    write_info(vdir, {"intro": "present", "intro_lang": "en", "intro_seconds": f"{(len(intro_audio)/intro_sr)+0.35:.2f}"})
                                except Exception:
                                    pass
                    except Exception:
                        audio_for_render = audio_path

                    # Clear TTS activity lock before heavy ffmpeg to enable GPU filters
                    try:
                        if os.path.isfile(tts_lock):
                            os.remove(tts_lock)
                    except Exception:
                        pass

                    # prefer cpu filters only if lock still present (should be False now)
                    prefer_cpu = False
                    try:
                        prefer_cpu = os.path.isfile(tts_lock)
                    except Exception:
                        prefer_cpu = False

                    build_video(
                        audio_path=audio_for_render,
                        background_dir=os.path.join(PROJECT_ROOT, bg_rel) if not os.path.isabs(bg_rel) else bg_rel,
                        effect_path=os.path.join(PROJECT_ROOT, eff_rel) if not os.path.isabs(eff_rel) else eff_rel,
                        font_path=os.path.join(PROJECT_ROOT, font_rel) if not os.path.isabs(font_rel) else font_rel,
                        highlight_color=parse_color(color_hex) if isinstance(color_hex, str) else hl,
                        output_path=vout,
                        max_duration_sec=args.max_duration,
                        subtitle_mode=v_mode,
                        project_dir=vdir,
                        quiet=args.quiet,
                        mirror_bg=m_mirror_bg,
                        mirror_eff=m_mirror_eff,
                        zoom_bg=m_zoom_bg,
                        zoom_eff=m_zoom_eff,
                        prefer_cpu_filters=prefer_cpu,
                        bg_audio_mix_ratio=mix_ratio,
                    )
                    try:
                        set_stage(vdir, "render", "complete")
                    except Exception:
                        pass
                    print(f"[render-worker] done: {vout}")
                    processed += 1
                    if args.limit is not None and processed >= args.limit:
                        break
                    # Release variant lock
                    if got_lock:
                        try:
                            os.remove(lock_path)
                        except Exception:
                            pass
                # Remove TTS activity lock after finishing this project's variants
                try:
                    if os.path.isfile(tts_lock):
                        os.remove(tts_lock)
                except Exception:
                    pass
                # Mark root project render as complete if all variants exist
                try:
                    all_ok = True
                    for vi in range(1, total_variants + 1):
                        if not os.path.isfile(_variant_video_path(proj, vi)):
                            all_ok = False
                            break
                    if all_ok:
                        set_stage(proj, "render", "complete")
                        # store variants count in root info
                        write_info(proj, {"variants": str(total_variants)})
                except Exception:
                    pass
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


