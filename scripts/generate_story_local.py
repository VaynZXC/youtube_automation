import os
import sys
import time
import argparse


# Ensure `src` on sys.path for package imports when run directly
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
if os.path.isdir(SRC_ROOT) and SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from ytstory.story import generate_outline, generate_section, count_words  # type: ignore


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a long YouTube story locally via Ollama in sections.")
    parser.add_argument(
        "--topic",
        type=str,
        default=(
            "My wife left me after 30 years… but then I found out why she really did it."
        ),
        help="Story topic/title",
    )
    parser.add_argument("--sections", type=int, default=12, help="Number of sections to generate")
    parser.add_argument("--words_per_section", type=int, default=420, help="Approximate words per section")
    parser.add_argument("--model", type=str, default="llama3.1:8b", help="Ollama model name")
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join("story", "story.txt"),
        help="Output file path",
    )
    args = parser.parse_args()

    output_dir = os.path.dirname(args.out)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    print("Generating outline…")
    outline_titles = generate_outline(args.topic, num_sections=args.sections, model_name=args.model)

    sections: list[str] = []
    for index, title in enumerate(outline_titles):
        print(f"[{index + 1}/{len(outline_titles)}] {title} …")
        start_time = time.time()
        section_text = generate_section(
            section_index=index,
            section_title=title,
            outline_titles=outline_titles,
            target_words=args.words_per_section,
            model_name=args.model,
        )
        elapsed = time.time() - start_time
        print(f"  done in {elapsed:.1f}s, words ~{count_words(section_text)}")
        sections.append(f"{index + 1}. {title}\n\n{section_text}\n")

    story = f"Title: {args.topic}\n\n" + "\n\n".join(sections)

    with open(args.out, "w", encoding="utf-8") as file:
        file.write(story)

    print(f"Saved: {args.out}")
    print(f"Words total: ~{count_words(story)}")


if __name__ == "__main__":
    main()



