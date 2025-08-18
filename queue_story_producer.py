import os
import sys
import time
import argparse
from datetime import datetime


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

from ytstory import story as story_gen  # type: ignore
from ytstory.status import set_stage, write_info  # type: ignore
from src.ytstory import llm as local_llm  # type: ignore
import random


def _read_text_file(file_path: str) -> str:
    """Return file contents or empty string on any error."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return ""


def _first_non_empty_line(file_path: str) -> str | None:
    """Return first non-empty trimmed line from file, or None."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    return s
    except Exception:
        pass
    return None


def _get_active_channel(project_root: str) -> str | None:
    """Pick active channel as the first non-empty line from channels/channels.txt."""
    path = os.path.join(project_root, "channels", "channels.txt")
    name = _first_non_empty_line(path)
    return name


def _read_channel_description_and_tags(project_root: str, channel_name: str) -> tuple[str, str]:
    """Load base description and tags for a channel. Returns (description, tags_csv)."""
    ch_dir = os.path.join(project_root, "channels", channel_name)
    desc_path = os.path.join(ch_dir, "description.txt")
    tags_path = os.path.join(ch_dir, "tags.txt")
    base_desc = _read_text_file(desc_path)
    base_tags = _read_text_file(tags_path)
    return base_desc, base_tags


def _sanitize_single_line(text: str, max_len: int | None = None) -> str:
    """Collapse whitespace and newlines to a single line; optionally clamp length."""
    s = " ".join((text or "").split())
    if max_len is not None and max_len > 0 and len(s) > max_len:
        s = s[:max_len].rstrip()
    return s


def _read_effect_opacity_ranges(project_root: str) -> dict[str, tuple[float, float]]:
    """Parse assets/effects/attribution.txt mapping 'file | min-max' (percents) to (min,max) in 0..1.

    Example line: 'vintage7.mp4 | 20-50' → {'vintage7.mp4': (0.20, 0.50)}
    """
    result: dict[str, tuple[float, float]] = {}
    path = os.path.join(project_root, "assets", "effects", "attribution.txt")
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                # split by '|'
                parts = [p.strip() for p in line.split("|")]
                if len(parts) != 2:
                    continue
                fname, rng = parts[0], parts[1]
                # acceptable rng formats: '20-50', '0.2-0.5', '20% - 50%'
                rng = rng.replace("%", "")
                if "-" not in rng:
                    continue
                a, b = [p.strip() for p in rng.split("-", 1)]
                try:
                    va = float(a)
                    vb = float(b)
                except Exception:
                    continue
                # If values are >1, assume percents
                if va > 1.0 or vb > 1.0:
                    va /= 100.0
                    vb /= 100.0
                # clamp and order
                lo = max(0.0, min(1.0, min(va, vb)))
                hi = max(0.0, min(1.0, max(va, vb)))
                if lo <= hi and fname:
                    result[fname] = (lo, hi)
    except Exception:
        pass
    return result


def _read_channels_list(project_root: str) -> list[str]:
    path = os.path.join(project_root, "channels", "channels.txt")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    except Exception:
        return []


def _select_channel_for_run(project_root: str, arg_channel: str | None) -> tuple[str, str, str]:
    """Resolve channel for this run and preload base description/tags.

    Returns (channel_name, base_desc, base_tags).
    """
    channels = _read_channels_list(project_root)
    default_name = arg_channel or (channels[0] if channels else None)
    chosen = default_name
    try:
        if arg_channel is None and sys.stdin and sys.stdin.isatty():
            # Interactive prompt once per run
            if channels:
                print("Available channels:")
                for idx, nm in enumerate(channels, 1):
                    print(f"  {idx}. {nm}")
            prompt = f"Channel [{default_name or 'ToriStory'}]: "
            user_in = input(prompt).strip()
            if user_in:
                # allow numeric index or explicit name
                if user_in.isdigit():
                    k = int(user_in)
                    if 1 <= k <= len(channels):
                        chosen = channels[k - 1]
                    else:
                        chosen = user_in
                else:
                    chosen = user_in
    except Exception:
        pass
    if not chosen:
        chosen = _get_active_channel(project_root) or "ToriStory"

    base_desc, base_tags = _read_channel_description_and_tags(project_root, chosen)
    if not base_desc:
        base_desc = (
            "Real-life dilemmas, anonymized and narrated. New uploads every day. "
            "Names and details are changed. Opinions are for entertainment, not advice."
        )
    if not base_tags:
        base_tags = (
            "relationship stories, relationship advice, dating stories, marriage drama, breakup stories, "
            "trust issues, red flags, boundaries, communication skills, family advice"
        )
    return chosen, base_desc, base_tags


def _generate_video_description(
    *,
    base_description: str,
    topic: str,
    story_text: str,
    hook_line: str,
    model: str = "llama3.2:3b",
) -> str:
    """Lightly paraphrase channel description with story context; keep one paragraph."""
    system = (
        "You rewrite YouTube video descriptions. Preserve the meaning, disclaimers, and any hashtags. "
        "Make subtle synonym changes and optionally weave in 1–2 topical keywords from the provided story topic/hook. "
        "Keep it in English, one short paragraph, no line breaks, no links or emojis."
    )
    user = (
        f"Base description:\n{base_description}\n\n"
        f"Story topic: {topic}\n"
        f"Thumbnail hook: {hook_line}\n\n"
        "Rewrite now as ONE short paragraph (250–400 characters). Return ONLY the paragraph."
    )
    out = local_llm.chat(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        model=model,
        temperature=0.7,
        num_predict=320,
        options={"num_ctx": 1024},
    )
    return _sanitize_single_line(out or "", max_len=500)


def _generate_video_tags(
    *,
    base_tags_csv: str,
    topic: str,
    hook_line: str,
    model: str = "llama3.2:3b",
) -> str:
    """Produce a varied, relevant comma-separated tags line. No hashtags, <=500 chars."""
    system = (
        "You rewrite YouTube TAGS (comma-separated). Keep them relevant, no hashtags (#). "
        "Lightly shuffle/reorder and swap some phrases with close synonyms. Add 1–2 topical phrases based on the topic/hook. "
        "Return a single comma-separated line, 10–18 tags total, max 500 characters."
    )
    user = (
        f"Base tags (comma-separated):\n{base_tags_csv}\n\n"
        f"Story topic: {topic}\n"
        f"Thumbnail hook: {hook_line}\n\n"
        "Return ONLY the comma-separated tag list."
    )
    out = local_llm.chat(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        model=model,
        temperature=0.65,
        num_predict=220,
        options={"num_ctx": 768},
    )
    # Normalize: split by comma, trim, dedupe, clamp
    parts = [p.strip() for p in (out or "").split(",") if p.strip()]
    seen: set[str] = set()
    norm: list[str] = []
    for p in parts:
        key = p.lower()
        if key not in seen:
            seen.add(key)
            norm.append(p)
        if len(norm) >= 18:
            break
    if not norm:
        # fallback: collapse base
        parts = [p.strip() for p in (base_tags_csv or "").split(",") if p.strip()]
        norm = parts[:12] if parts else []
    tags_line = ", ".join(norm)
    return _sanitize_single_line(tags_line, max_len=500)


def write_text(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def find_next_project_dir(base_dir: str, prefix: str = "project") -> str:
    os.makedirs(base_dir, exist_ok=True)
    try:
        existing = [name for name in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, name))]
    except Exception:
        existing = []
    max_n = 0
    import re as _re
    pattern = _re.compile(rf"^{_re.escape(prefix)}(\d+)$")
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Queue producer: generate story-only projects (root-level)")
    ap.add_argument("--topic", default="A life-changing secret revealed after years")
    ap.add_argument("--target_words", type=int, default=1000)
    ap.add_argument("--count", type=int, default=10, help="How many projects to prepare")
    ap.add_argument("--sleep", type=float, default=0.5, help="Pause between projects (s)")
    ap.add_argument("--test", action="store_true", help="Limit text size (faster)")
    # channel selection removed: channels are assigned per-variant at render stage
    args = ap.parse_args()

    # Interactive overrides: ask how many projects and the topic
    try:
        if sys.stdin and sys.stdin.isatty():
            # Count
            def _ask_count(default_val: int) -> int:
                while True:
                    raw = input(f"Сколько проектов создать? [{default_val}]: ").strip()
                    if not raw:
                        return int(default_val)
                    try:
                        val = int(raw)
                        if val > 0:
                            return val
                    except Exception:
                        pass
                    print("Введите целое число > 0.")

            args.count = _ask_count(args.count)

            # Topic
            topic_raw = input(f"Тема/идея истории [{args.topic}]: ").strip()
            if topic_raw:
                args.topic = topic_raw
    except Exception:
        pass

    # Precompute session pools for unique random backgrounds/effects
    # Backgrounds: only from assets/videos/walking/* subfolders that contain video files
    videos_root = os.path.join(PROJECT_ROOT, "assets", "videos", "walking")
    bg_all: list[str] = []
    try:
        for d in sorted(os.listdir(videos_root)):
            full = os.path.join(videos_root, d)
            if not os.path.isdir(full):
                continue
            try:
                has_vid = any(
                    name.lower().endswith((".mp4", ".mov", ".avi"))
                    for name in os.listdir(full)
                )
            except Exception:
                has_vid = False
            if has_vid:
                bg_all.append(os.path.join("assets", "videos", "walking", d))
    except Exception:
        pass

    # Effects pool from assets/effects
    effects_dir_abs = os.path.join(PROJECT_ROOT, "assets", "effects")
    eff_all: list[str] = []
    try:
        eff_all = [
            os.path.join("assets", "effects", f)
            for f in sorted(os.listdir(effects_dir_abs))
            if f.lower().endswith((".mp4", ".mov", ".avi"))
        ]
    except Exception:
        pass

    # Fallbacks if nothing found
    if not bg_all:
        bg_all = [os.path.join("assets", "videos", "walking")]
    if not eff_all:
        eff_all = [os.path.join("assets", "effects", "vintage1.mp4")]

    # Session pools and pair-tracker to maximize uniqueness
    import collections
    bg_pool = list(bg_all)
    eff_pool = list(eff_all)
    random.shuffle(bg_pool)
    random.shuffle(eff_pool)
    used_pairs: set[tuple[str, str]] = set()
    total_pairs = len(bg_all) * len(eff_all)

    # Build session narrator plan with 1:8 ratio (female:male)
    # e.g., for N projects -> roughly N/9 female and the rest male, randomized order
    total = int(args.count)
    num_female = max(0, round(total / 5))
    num_male = max(0, total - num_female)
    narrator_plan = ["female"] * num_female + ["male"] * num_male
    random.shuffle(narrator_plan)

    # Channel is assigned later per-variant in render worker; no channel at this stage

    # Preload effect opacity mapping once per run
    eff_opacity_ranges = _read_effect_opacity_ranges(PROJECT_ROOT)

    for i in range(args.count):
        project_dir = find_next_project_dir(base_dir=os.path.join(PROJECT_ROOT, "final"), prefix="project")
        os.makedirs(project_dir, exist_ok=True)
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[story-producer] creating {project_dir} ({i+1}/{args.count})")

        # init status: story processing; tts/render pending
        info_path = os.path.join(project_dir, "info.txt")
        write_text(
            info_path,
            (
                f"Created: {created_at}\n"
                f"Topic: {args.topic}\n"
                f"Target words: {args.target_words}\n"
                f"story: processing\n"
                f"tts: pending\n"
                f"render: pending\n"
            ),
        )

        # random asset choices (не пишем в корневой info, т.к. теперь вариативность на уровне vXX)
        try:
            # narrator preference for this project (from session plan)
            planned_gender = None
            try:
                planned_gender = narrator_plan[i] if i < len(narrator_plan) else None
            except Exception:
                planned_gender = None

            # narrator/voice will be decided later by LLM and TTS stages

            # background/effect unique pairing within session
            def _pick_unique_pair() -> tuple[str, str]:
                nonlocal bg_pool, eff_pool, used_pairs
                if not bg_pool:
                    bg_pool = list(bg_all)
                    random.shuffle(bg_pool)
                if not eff_pool:
                    eff_pool = list(eff_all)
                    random.shuffle(eff_pool)
                # try all combinations from current pools in random order
                bgs_try = list(bg_pool)
                random.shuffle(bgs_try)
                for bg_candidate in bgs_try:
                    eff_try = list(eff_pool)
                    random.shuffle(eff_try)
                    for eff_candidate in eff_try:
                        if (bg_candidate, eff_candidate) not in used_pairs:
                            # remove chosen from pools
                            try:
                                bg_pool.remove(bg_candidate)
                            except ValueError:
                                pass
                            try:
                                eff_pool.remove(eff_candidate)
                            except ValueError:
                                pass
                            return bg_candidate, eff_candidate
                # no available new pair from current pools
                if total_pairs > 0 and len(used_pairs) >= total_pairs:
                    # all pairs exhausted → reset pair history
                    used_pairs.clear()
                    return _pick_unique_pair()
                # refresh effect pool and retry
                eff_pool = list(eff_all)
                random.shuffle(eff_pool)
                return _pick_unique_pair()

            background_choice, effect_choice = _pick_unique_pair()
            used_pairs.add((background_choice, effect_choice))

            # font
            fonts_dir = os.path.join(PROJECT_ROOT, "assets", "fonts")
            font_files = [os.path.join("assets", "fonts", f) for f in sorted(os.listdir(fonts_dir)) if f.lower().endswith((".ttf", ".otf"))]
            font_choice = random.choice(font_files) if font_files else os.path.join("assets", "fonts", "Impact.ttf")

            # effect_color: vivid but not too bright/dull (HSV with luminance guard) → #RRGGBB
            try:
                import colorsys as _colorsys
                def _rand_color_hex() -> str:
                    for _ in range(12):
                        h = random.random()
                        s = random.uniform(0.72, 0.96)  # avoid dull (low saturation)
                        v = random.uniform(0.58, 0.78)  # avoid very bright/dark
                        r, g, b = _colorsys.hsv_to_rgb(h, s, v)
                        # perceived luminance (approx, sRGB)
                        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                        if 0.30 <= lum <= 0.65:
                            return "#%02X%02X%02X" % (int(r * 255), int(g * 255), int(b * 255))
                    return "#8000E4"
                color_choice = _rand_color_hex()
            except Exception:
                color_choice = "#8000E4"

            # random low-cost uniqueness for video
            def _rand_bool(p: float) -> bool:
                try:
                    return random.random() < float(p)
                except Exception:
                    return False

            fx_mirror_bg = _rand_bool(0.5)
            fx_mirror_eff = _rand_bool(0.35)
            fx_zoom_bg = (round(random.uniform(1.02, 1.05), 3) if _rand_bool(0.7) else 1.0)
            fx_zoom_eff = (round(random.uniform(1.01, 1.04), 3) if _rand_bool(0.6) else 1.0)

            # Pick opacity for effect based on attribution ranges (if present)
            try:
                eff_name = os.path.basename(effect_choice)
                lo_hi = eff_opacity_ranges.get(eff_name)
                if lo_hi:
                    lo, hi = lo_hi
                    # uniform random in [lo, hi]
                    opacity = random.uniform(lo, hi)
                else:
                    opacity = 0.3
            except Exception:
                opacity = 0.3

            # Pick very subtle contrast factor: randomly lower or raise by up to 1%
            try:
                delta = random.uniform(-0.01, 0.01)
                contrast = 1.0 + delta
                # clamp to ultra-narrow bounds (±1%)
                contrast = max(0.99, min(1.01, contrast))
            except Exception:
                contrast = 1.0

            pass
        except Exception:
            pass

        model_name = "llama3.2:3b"
        # progress bar
        last_len = 0

        def _progress(curr: int, total: int, elapsed: float) -> None:
            nonlocal last_len
            total = max(1, total)
            pct = max(0.0, min(1.0, curr / total))
            line = f"[story] {os.path.basename(project_dir)} {curr}/{total} ({int(pct*100)}%) t+{int(elapsed)}s"
            pad = " " * max(0, last_len - len(line))
            print("\r" + line + pad, end="", flush=True)
            last_len = len(line)

        text = story_gen.generate_story_streaming(
            topic=args.topic,
            target_words=(200 if args.test else args.target_words),
            model_name=model_name,
            on_progress=_progress,
            narrator_preference=None,
        )
        # clear progress line
        if last_len:
            print("\r" + " " * last_len + "\r", end="", flush=True)
        # Extract narrator header if present and save to info.txt, remove from text
        try:
            import re as _re2
            header_re = _re2.compile(r"^\s*(?:VOICE|Narrator|narrator)\s*:\s*(male|female)\b", _re2.IGNORECASE)
            lines = text.splitlines()
            narrator_detected = None
            if lines:
                m = header_re.match(lines[0])
                if m:
                    narrator_detected = m.group(1).strip().lower()
                    lines = lines[1:]
            text = ("\n".join(lines)).lstrip()
            if narrator_detected:
                write_info(project_dir, {"narrator": narrator_detected})
        except Exception:
            pass

        if args.test:
            text = " ".join(text.split()[:200])

        story_txt = os.path.join(project_dir, "story.txt")
        write_text(story_txt, text)

        # Generate catchy thumbnail hook via local LLM
        try:
            hook_prompt_messages = [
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
                        f"Topic: {args.topic}\n\n"
                        "Write the best thumbnail hook for this story."
                    ),
                },
            ]
            hook = local_llm.chat(hook_prompt_messages, model="llama3.2:3b", temperature=0.6, num_predict=48)
            hook_line = (hook or "").strip().replace("\n", " ")
            # Extract highlight
            hl_start = hook_line.find("[[H]]")
            hl_end = hook_line.find("[[/H]]")
            highlight = None
            if hl_start != -1 and hl_end != -1 and hl_end > hl_start:
                highlight = hook_line[hl_start + 5 : hl_end].strip()
                hook_line = (hook_line[:hl_start] + highlight + hook_line[hl_end + 6 :]).strip()
            # Derive proper scene description (exactly 4 sentences) from story text
            try:
                from ytstory.story import extract_thumbnail_scene_sentences  # type: ignore
                scene_summary = extract_thumbnail_scene_sentences(text, model_name="llama3.2:3b", num_sentences=3)
            except Exception:
                scene_summary = highlight or ""
            write_info(project_dir, {
                "video_title": hook_line,
                "thumbnail_scene": scene_summary,
            })

            # Description and tags are generated per-variant in render worker based on assigned channel
            # Auto-generate preview if LEONARDO_API_KEY is set (env or channels/tokens/leonardo*.txt)
            try:
                def _read_leonardo_key() -> str | None:
                    k = os.getenv("LEONARDO_API_KEY")
                    if k:
                        return k.strip()
                    cand = [
                        os.path.join(PROJECT_ROOT, "channels", "tokens", "leonardo.txt"),
                        os.path.join(PROJECT_ROOT, "channels", "tokens", "leonardo_api_key.txt"),
                    ]
                    for p in cand:
                        try:
                            if os.path.isfile(p):
                                with open(p, "r", encoding="utf-8") as f:
                                    v = f.read().strip()
                                    if v:
                                        return v
                        except Exception:
                            pass
                    return None

                api_key = _read_leonardo_key()
                if api_key and scene_summary:
                    from scripts.make_thumbnail_leonardo import (
                        leonardo_generate_photoreal,
                        leonardo_poll_generation,
                        _download_first_image,
                    )
                    gen_id = leonardo_generate_photoreal(
                        api_key=api_key,
                        prompt=scene_summary,
                        width=1024,
                        height=576,
                        preset_style="CINEMATIC",
                    )
                    data = leonardo_poll_generation(api_key, gen_id)
                    img = _download_first_image(data)
                    outp = os.path.join(project_dir, "thumbnail.png")
                    img.save(outp)
                    print(f"[thumb] saved: {outp}")
                else:
                    print("[thumb] skipped: no Leonardo API key found (set LEONARDO_API_KEY or channels/tokens/leonardo*.txt)")
            except Exception:
                print("[thumb] generation failed")
        except Exception:
            # Non-fatal; continue pipeline
            pass

        # mark phase: story complete
        try:
            set_stage(project_dir, "story", "complete")
        except Exception:
            pass

        print(f"[story-producer] ready: {os.path.join(project_dir, 'story.txt')}")
        time.sleep(args.sleep)

    print("[story-producer] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import os
import sys
import time
import argparse
from datetime import datetime

# Ensure project root and src
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
for p in (PROJECT_ROOT, SRC_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from ytstory import story as story_gen  # type: ignore
from make_full_video import find_next_project_dir  # type: ignore


def write_text(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def main() -> int:
    ap = argparse.ArgumentParser(description="Queue producer: generate story-only projects")
    ap.add_argument("--topic", default="A life-changing secret revealed after years")
    ap.add_argument("--target_words", type=int, default=3800)
    ap.add_argument("--count", type=int, default=50, help="How many projects to prepare")
    ap.add_argument("--sleep", type=float, default=0.5, help="Pause between projects (s)")
    ap.add_argument("--test", action="store_true", help="Limit text size (faster)")
    args = ap.parse_args()

    # Interactive overrides: ask how many projects and the topic
    try:
        if sys.stdin and sys.stdin.isatty():
            # Count
            def _ask_count(default_val: int) -> int:
                while True:
                    raw = input(f"Сколько проектов создать? [{default_val}]: ").strip()
                    if not raw:
                        return int(default_val)
                    try:
                        val = int(raw)
                        if val > 0:
                            return val
                    except Exception:
                        pass
                    print("Введите целое число > 0.")

            args.count = _ask_count(args.count)

            # Topic
            topic_raw = input(f"Тема/идея истории [{args.topic}]: ").strip()
            if topic_raw:
                args.topic = topic_raw
    except Exception:
        pass

    for i in range(args.count):
        project_dir = find_next_project_dir(base_dir="final", prefix="project")
        os.makedirs(project_dir, exist_ok=True)
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[story-producer] creating {project_dir} ({i+1}/{args.count})")

        # Generate story
        model_name = "llama3.2:3b"
        text = story_gen.generate_story_streaming(
            topic=args.topic,
            target_words=(200 if args.test else args.target_words),
            model_name=model_name,
            on_progress=None,
        )
        if args.test:
            # keep short for test pipe
            text = "\n".join(text.split()[:200])

        story_txt = os.path.join(project_dir, "story.txt")
        write_text(story_txt, text)

        info_path = os.path.join(project_dir, "info.txt")
        write_text(info_path, f"Created: {created_at}\nTopic: {args.topic}\nTarget words: {args.target_words}\n")

        print(f"[story-producer] ready: {story_txt}")
        time.sleep(args.sleep)

    print("[story-producer] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


