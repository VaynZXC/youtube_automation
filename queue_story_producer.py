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
from make_full_video import find_next_project_dir  # type: ignore
from ytstory.status import set_stage, write_info  # type: ignore
from src.ytstory import llm as local_llm  # type: ignore
import random


def write_text(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def main() -> int:
    ap = argparse.ArgumentParser(description="Queue producer: generate story-only projects (root-level)")
    ap.add_argument("--topic", default="A life-changing secret revealed after years")
    ap.add_argument("--target_words", type=int, default=1000)
    ap.add_argument("--count", type=int, default=50, help="How many projects to prepare")
    ap.add_argument("--sleep", type=float, default=0.5, help="Pause between projects (s)")
    ap.add_argument("--test", action="store_true", help="Limit text size (faster)")
    args = ap.parse_args()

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

    for i in range(args.count):
        project_dir = find_next_project_dir(base_dir=os.path.join(PROJECT_ROOT, "final"), prefix="project")
        os.makedirs(project_dir, exist_ok=True)
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[story-producer] creating {project_dir} ({i+1}/{args.count})")

        # init status: story processing; tts/render pending
        info_path = os.path.join(project_dir, "info.txt")
        write_text(info_path, f"Created: {created_at}\nTopic: {args.topic}\nTarget words: {args.target_words}\nstory: processing\ntts: pending\nrender: pending\n")

        # random asset choices written to info.txt for downstream stages
        try:
            # narrator preference for this project (from session plan)
            planned_gender = None
            try:
                planned_gender = narrator_plan[i] if i < len(narrator_plan) else None
            except Exception:
                planned_gender = None

            # voice: pick to match planned_gender; if no plan, bias to male (80%)
            voices_root = os.path.join(PROJECT_ROOT, "assets", "audio", "voices")
            male_dir = os.path.join(voices_root, "male")
            female_dir = os.path.join(voices_root, "female")
            def _collect(dir_path: str, sub: str) -> list[str]:
                return [
                    os.path.join("assets", "audio", "voices", sub, f)
                    for f in (sorted(os.listdir(dir_path)) if os.path.isdir(dir_path) else [])
                    if f.lower().endswith((".wav", ".mp3", ".flac", ".m4a", ".ogg"))
                ]
            males = _collect(male_dir, "male")
            females = _collect(female_dir, "female")
            # fallback: root files with gender hints
            try:
                root_files_full = [f for f in sorted(os.listdir(voices_root)) if os.path.isfile(os.path.join(voices_root, f))]
            except Exception:
                root_files_full = []
            root_files = [os.path.join("assets", "audio", "voices", f) for f in root_files_full if f.lower().endswith((".wav", ".mp3", ".flac", ".m4a", ".ogg"))]
            if not males:
                males = [v for v in root_files if any(k in v.lower() for k in ["male", "man", "m_"])]
            if not females:
                females = [v for v in root_files if any(k in v.lower() for k in ["female", "woman", "f_"])]

            def _pick_voice_for(g: str) -> str:
                pool = males if g == "male" else females
                if pool:
                    return random.choice(pool)
                all_vs = males + females + root_files
                return random.choice(all_vs) if all_vs else os.path.join("assets", "audio", "voices", "female.wav")

            gender = (planned_gender or ("male" if random.random() < 0.8 else "female")).lower()
            if gender not in ("male", "female"):
                gender = "male"
            voice_choice = _pick_voice_for(gender)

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

            write_info(project_dir, {
                "voice": voice_choice,
                "effect": effect_choice,
                "background": background_choice,
                "font": font_choice,
                "effect_color": color_choice,
                "narrator": gender,
                # store fx config for render stage
                "fx_mirror_bg": str(fx_mirror_bg).lower(),
                "fx_mirror_eff": str(fx_mirror_eff).lower(),
                "fx_zoom_bg": f"{fx_zoom_bg}",
                "fx_zoom_eff": f"{fx_zoom_eff}",
            })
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

        # narrator preference derived from chosen voice in info
        try:
            from ytstory.status import read_info as _read_info
            meta_for_narr = _read_info(project_dir)
            narrator_pref = (meta_for_narr.get("narrator") or "").strip().lower() or None
        except Exception:
            narrator_pref = None

        text = story_gen.generate_story_streaming(
            topic=args.topic,
            target_words=(200 if args.test else args.target_words),
            model_name=model_name,
            on_progress=_progress,
            narrator_preference=narrator_pref,
        )
        # clear progress line
        if last_len:
            print("\r" + " " * last_len + "\r", end="", flush=True)
        # No post-hoc narrator or voice overrides — voice/narrator fixed up front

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
            write_info(project_dir, {
                "thumbnail_hook": hook_line,
                "thumbnail_highlight": (highlight or ""),
            })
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


