import argparse
import os
import sys
import time
import math
import shutil
from typing import List


# Ensure `src` in path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from ytstory.story import generate_outline, stream_section, estimate_words_from_text  # type: ignore


def format_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def render_progress(curr_words: int, total_words: int, start_time: float, bar_len: int = 40) -> str:
    pct = 0.0 if total_words <= 0 else min(1.0, curr_words / max(1, total_words))
    filled = math.floor(pct * bar_len)
    bar = "#" * filled + "-" * (bar_len - filled)
    elapsed = time.time() - start_time
    return f"[{bar}] {pct*100:5.1f}% | {curr_words}/{total_words} words | t+{format_duration(elapsed)}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Ultra-fast local story generation with streaming and live progress.")
    ap.add_argument("--topic", type=str, required=False, default="A shocking truth revealed at midnight")
    ap.add_argument("--target_words", type=int, required=False, default=1000)
    ap.add_argument("--model", type=str, default="llama3.2:3b", help="Fast local model for speed")
    ap.add_argument("--ollama_parallel", type=int, default=None, help="Override OLLAMA_NUM_PARALLEL for this run")
    ap.add_argument("--out", type=str, default=os.path.join("story", "story_fast.txt"))
    ap.add_argument("--sections", type=int, default=None, help="Override number of sections")
    ap.add_argument("--min_words_per_section", type=int, default=180)
    ap.add_argument("--max_words_per_section", type=int, default=320)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # Compute sections/words
    if args.sections is None:
        # Aim 5–8 sections for 1000 words to parallelize thinking and reduce per-call latency
        sections = max(4, min(12, round(args.target_words / 200)))
    else:
        sections = max(1, args.sections)
    words_per_section = max(args.min_words_per_section, min(args.max_words_per_section, round(args.target_words / sections)))

    print(f"Fast mode: topic='{args.topic}', target~{args.target_words} words, sections={sections}, ~{words_per_section} w/section")
    print(f"Model: {args.model}")
    if args.ollama_parallel is not None:
        os.environ["OLLAMA_NUM_PARALLEL"] = str(max(1, int(args.ollama_parallel)))

    # Prepare outline (single non-streaming quick call)
    t0 = time.time()
    outline = generate_outline(args.topic, num_sections=sections, model_name=args.model)
    print("Outline ready.")

    # Stream per-section with live progress
    total_target = args.target_words
    total_words = 0
    parts: List[str] = []
    start_time = time.time()

    # Non-blocking console dimensions for nice clear-line updates
    def clear_line():
        cols = shutil.get_terminal_size((100, 20)).columns
        print("\r" + " " * (cols - 1) + "\r", end="", flush=True)

    for i, title in enumerate(outline):
        print(f"Section {i+1}/{len(outline)}: {title}")
        buf: List[str] = []
        section_words = 0
        last_render = 0.0
        for chunk, stats in stream_section(
            section_index=i,
            section_title=title,
            outline_titles=outline,
            target_words=words_per_section,
            model_name=args.model,
        ):
            if chunk:
                buf.append(chunk)
                # Update counts cheaply (approximate)
                section_words += chunk.count(" ") + chunk.count("\n")
                total_words += chunk.count(" ") + chunk.count("\n")
                # Throttle console updates to ~15 fps
                now = time.time()
                if now - last_render > 1/15:
                    clear_line()
                    print(render_progress(total_words, total_target, start_time), end="", flush=True)
                    last_render = now
            if stats is not None:
                # final stats for this section
                pass
        # finalize section text and re-estimate words precisely
        section_text = "".join(buf).strip()
        section_words = estimate_words_from_text(section_text)
        # adjust total based on precise count
        total_words = sum(estimate_words_from_text(p) for p in parts) + section_words
        parts.append(f"{i+1}. {title}\n\n{section_text}\n")
        clear_line()
        print(render_progress(total_words, total_target, start_time), end="\n", flush=True)

    story = f"Title: {args.topic}\n\n" + "\n\n".join(parts)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(story)

    elapsed = time.time() - start_time
    print(f"Saved -> {args.out}")
    print(f"Total words (est): ~{estimate_words_from_text(story)} | Time: {elapsed:.2f}s ({format_duration(elapsed)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


