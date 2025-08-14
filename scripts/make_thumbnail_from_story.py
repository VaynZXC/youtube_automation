import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Optional, Tuple, List
import re


def find_latest_story(final_dir: Path) -> Optional[Path]:
    candidates = list(final_dir.glob("project*/story.txt"))
    if not candidates:
        # fallback: any story.txt in tree
        candidates = list(final_dir.rglob("story.txt"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def make_hook_with_llm(story_text: str) -> Tuple[str, Optional[str]]:
    # Lazy import to avoid heavy deps at startup and handle pathing
    import sys
    root = Path(__file__).resolve().parents[1]
    src_root = root / "src"
    if os.fspath(src_root) not in sys.path:
        sys.path.insert(0, os.fspath(src_root))
    from ytstory import llm as local_llm  # type: ignore

    messages = [
        {
            "role": "system",
            "content": (
                "You write ULTRA-CATCHY short hooks for YouTube thumbnails. "
                "Rules: 5-10 words, ALL CAPS, English, no punctuation except apostrophes. "
                "Mark exactly ONE phrase (1-3 words) to highlight by wrapping with [[H]] and [[/H]]."
            ),
        },
        {
            "role": "user",
            "content": (
                "Write one thumbnail hook for this story:\n\n" + story_text[:4000]
            ),
        },
    ]
    hook = local_llm.chat(messages, model="llama3.2:3b", temperature=0.6, num_predict=64)
    line = (hook or "").strip().replace("\n", " ")
    hl_start = line.find("[[H]]")
    hl_end = line.find("[[/H]]")
    highlight: Optional[str] = None
    if hl_start != -1 and hl_end != -1 and hl_end > hl_start:
        highlight = line[hl_start + 5 : hl_end].strip()
        line = (line[:hl_start] + highlight + line[hl_end + 6 :]).strip()
    return line, highlight


def read_info_hook(project_dir: Path) -> Tuple[Optional[str], Optional[str]]:
    info_path = project_dir / "info.txt"
    if not info_path.exists():
        return None, None
    try:
        content = info_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None, None
    hook, highlight = None, None
    for line in content.splitlines():
        if line.lower().startswith("thumbnail_hook:"):
            hook = line.split(":", 1)[1].strip()
        elif line.lower().startswith("thumbnail_highlight:"):
            highlight = line.split(":", 1)[1].strip()
    return hook, highlight


def sanitize_hook(text: str) -> str:
    t = (text or "").strip().upper()
    # keep letters, digits, apostrophes and spaces
    t = re.sub(r"[^A-Z0-9' ]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    # dedupe consecutive duplicate words
    words = t.split()
    dedup = []
    for w in words:
        if not dedup or dedup[-1] != w:
            dedup.append(w)
    # clamp 5–10 words
    if len(dedup) < 5:
        t = " ".join(dedup)
    else:
        t = " ".join(dedup[:10])
    return t


def _tokenize(text: str) -> List[str]:
    t = (text or "").lower()
    t = re.sub(r"[^a-zа-я0-9 ]+", " ", t)
    words = [w for w in t.split() if len(w) > 2]
    return words


def _pick_dataset_reference(root: Path, story_text: str) -> Optional[str]:
    ds_dir = root / "assets" / "images" / "dataset"
    if not ds_dir.exists():
        return None
    story_tokens = set(_tokenize(story_text))
    best_caption = None
    best_score = 0
    for img in ds_dir.glob("*.txt"):
        try:
            caption = img.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        tokens = set(_tokenize(caption))
        score = len(tokens & story_tokens)
        # boost some environment words typical for our style
        for bonus in ("store", "supermarket", "market", "shop", "гипермаркет", "магаз", "скандал", "очеред", "ребенок", "малыш", "холл"):
            if bonus in tokens:
                score += 2
        if score > best_score:
            best_score = score
            best_caption = caption.strip()
    return best_caption


def derive_style_from_story(story_text: str) -> str:
    s = story_text.lower()
    female_keys = ["жена", "женщина", "мать", "девушка", "wife", "woman", "mother", "girl"]
    male_keys = ["муж", "мужчина", "отец", "парень", "husband", "man", "father", "boyfriend"]
    subject_gender = "woman" if any(k in s for k in female_keys) and not any(k in s for k in male_keys) else (
        "man" if any(k in s for k in male_keys) else "person"
    )

    # Prefer cinematic photorealistic style similar to our dataset thumbnails
    style_core = (
        "CINEMATIC PHOTO, dramatic moment in a public place (grocery store aisle or similar), "
        "photorealistic faces, real lighting, shallow depth of field, bokeh, 35mm lens, high dynamic range, "
        "rule of thirds, subject framed on the right leaving negative space on the left, no text, no watermark"
    )
    # Try to pull a closest dataset caption and hint style
    root = Path(__file__).resolve().parents[1]
    ref_caption = _pick_dataset_reference(root, story_text)
    ref_hint = f"; style similar to: {ref_caption}" if ref_caption else ""
    art = f"{style_core}; a {subject_gender} and crowd reaction, intense expressions{ref_hint}."
    return art


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate thumbnail from latest story using Eden AI")
    ap.add_argument("--api-key", type=str, default=os.getenv("EDENAI_API_KEY"), help="Eden AI API key")
    ap.add_argument("--project", type=str, default="", help="Project directory; if empty pick latest in final/")
    ap.add_argument("--providers", type=str, default="openai")
    ap.add_argument("--resolution", type=str, default="1792x1024")
    args = ap.parse_args()

    if not args.api_key:
        raise SystemExit("Missing Eden AI key. Pass --api-key or set EDENAI_API_KEY.")

    root = Path(__file__).resolve().parents[1]
    final_dir = root / "final"
    if args.project:
        project_dir = Path(args.project)
    else:
        latest_story = find_latest_story(final_dir)
        if not latest_story:
            raise SystemExit("No story.txt found under final/.")
        project_dir = latest_story.parent

    story_path = project_dir / "story.txt"
    if not story_path.exists():
        raise SystemExit(f"Story not found: {story_path}")
    story_text = story_path.read_text(encoding="utf-8", errors="ignore")

    # Prefer hook/highlight from info.txt if present; else generate
    hook, highlight = read_info_hook(project_dir)
    if not hook:
        hook, highlight = make_hook_with_llm(story_text)
    hook = sanitize_hook(hook)

    # Output path
    out_path = project_dir / "thumbnail.png"

    cmd = [
        os.fspath(Path(os.sys.executable)),
        os.fspath(root / "scripts" / "make_thumbnail_edenai.py"),
        "--api-key",
        args.api_key,
        "--style",
        derive_style_from_story(story_text),
        "--image-only",
        "--right-only",
        "--white-bg",
        "--fit-height",
        "--fit-margin-y-pct",
        "0.00",
        "--overscan",
        "1.03",
        "--offset-x-pct",
        "0.20",
        "--subject-scale",
        "0.40",
        "--autotrim-white",
        "248",
        "--mask-thr",
        "245",
        "--flip-left",
        "--providers",
        args.providers,
        "--resolution",
        args.resolution,
        "--out",
        os.fspath(out_path),
    ]
    # Мы намеренно не рендерим текст сейчас; при необходимости можно включить ниже
    # if highlight:
    #     cmd.extend(["--highlight", highlight])

    subprocess.run(cmd, check=True)
    print(json.dumps({"project": os.fspath(project_dir), "thumbnail": os.fspath(out_path), "hook": hook, "highlight": highlight or ""}))


if __name__ == "__main__":
    main()


