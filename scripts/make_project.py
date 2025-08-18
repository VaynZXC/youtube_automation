import os
import re
import sys
import time
from datetime import datetime
from typing import List, Optional, Tuple

# Ensure project root is on sys.path when the script is invoked from anywhere
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

# Import story generation utilities (Ollama-powered)
from ytstory import story as story_gen  # type: ignore

# Import TTS helpers
from ytstory.tts import (  # type: ignore
    split_text_to_chunks,
    load_tts_model,
    synthesize_chunks,
    write_wav,
)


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


def list_voice_files(voices_dir: str) -> List[str]:
    if not os.path.isdir(voices_dir):
        return []
    entries = []
    for name in sorted(os.listdir(voices_dir)):
        if name.lower().endswith((".wav", ".mp3", ".flac", ".m4a", ".ogg")):
            entries.append(os.path.join(voices_dir, name))
    return entries


def prompt_voice_file(voices_dir: str = os.path.join("assets", "audio", "voices")) -> str:
    voices = list_voice_files(voices_dir)
    if not voices:
        print(f"No voice files found in '{voices_dir}'.")
        while True:
            path = input("Enter path to a reference voice file (wav/mp3): ").strip().strip('"')
            if os.path.isfile(path):
                return path
            print("File not found. Try again.")

    print("Select voice:")
    for idx, path in enumerate(voices, start=1):
        print(f"  {idx}. {os.path.basename(path)}")
    while True:
        user = input(f"Choose [1-{len(voices)}]: ").strip()
        try:
            sel = int(user)
            if 1 <= sel <= len(voices):
                return voices[sel - 1]
        except ValueError:
            pass
        print("Invalid choice. Try again.")


def compute_sections_and_words(target_words: int, default_words_per_section: int = 420) -> Tuple[int, int]:
    sections = max(4, round(target_words / default_words_per_section))
    sections = min(sections, 20)
    words_per_section = max(200, round(target_words / sections))
    return sections, words_per_section


def generate_story_text(topic: str, target_words: int, model_name: str = "llama3.2:3b") -> str:
    """Streaming-first story generation for speed; returns TTS-ready plain text.

    The outline + per-section streaming keeps the speed and scales to ~4k words.
    """
    print("Fast streaming generation …")
    return story_gen.generate_story_streaming(topic=topic, target_words=target_words, model_name=model_name)


def find_next_project_dir(base_dir: str = "final", prefix: str = "project") -> str:
    os.makedirs(base_dir, exist_ok=True)
    existing = [name for name in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, name))]
    max_n = 0
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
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
    print("=== Make Story Project (Local LLM + Local TTS) ===")
    topic = prompt_with_default("Enter story topic", "A life-changing secret revealed after years")
    target_words = prompt_int_with_default("Approximate total words", 3800, 600, 10000)
    voice_path = prompt_voice_file(os.path.join("assets", "audio", "voices"))

    # Create project dir
    project_dir = find_next_project_dir(base_dir="final", prefix="project")
    os.makedirs(project_dir, exist_ok=True)
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"Project directory: {project_dir} (created {created_at})")

    # 1) Generate story text with local LLM via Ollama (fast streaming with progress)
    model_name = "llama3.2:3b"
    print(f"Using LLM model: {model_name}")
    start_gen = time.time()
    def on_progress(curr: int, total: int, elapsed: float) -> None:
        pct = 0 if total <= 0 else min(1.0, curr / max(1, total))
        bar_len = 30
        filled = int(pct * bar_len)
        bar = "#" * filled + "-" * (bar_len - filled)
        sys.stdout.write(f"\r[{bar}] {pct*100:5.1f}% | {curr}/{total} words | t+{int(elapsed):02d}s")
        sys.stdout.flush()
    print("Fast streaming generation …")
    story_text = story_gen.generate_story_streaming(topic=topic, target_words=target_words, model_name=model_name, on_progress=on_progress)
    sys.stdout.write("\n")
    sys.stdout.flush()
    print(f"Text generated in {time.time() - start_gen:.2f}s")

    story_txt_path = os.path.join(project_dir, "story.txt")
    with open(story_txt_path, "w", encoding="utf-8") as f:
        f.write(story_text)
    print(f"Saved text -> {story_txt_path}")

    # 1.5) Immediately write initial info with CTR-optimized thumbnail scene
    info_path = os.path.join(project_dir, "info.txt")
    try:
        from ytstory.story import generate_clickable_thumbnail_scenes, extract_thumbnail_scene_sentences  # type: ignore
        best_prompt, all_prompts = generate_clickable_thumbnail_scenes(
            story_text, model_name=model_name, num_options=3
        )
        # Human-readable scene summary: exactly 4 sentences (characters, location, style, composition/prop)
        scene_summary = extract_thumbnail_scene_sentences(story_text, model_name=model_name, num_sentences=3)
    except Exception:
        best_prompt, all_prompts, scene_summary = "", [], ""
    with open(info_path, "w", encoding="utf-8") as f:
        f.write(f"Created: {created_at}\n")
        f.write(f"Topic: {topic}\n")
        f.write(f"Target words: {target_words}\n")
        if scene_summary:
            f.write(f"thumbnail_scene: {scene_summary}\n")
        if all_prompts:
            f.write(f"thumbnail_scene_alternatives: {' | '.join(all_prompts)}\n")

    # 1.6) Auto-generate preview image via Leonardo AI if API key is set
    try:
        api_key = os.getenv("LEONARDO_API_KEY")
        if api_key:
            from scripts.make_thumbnail_leonardo import (
                leonardo_generate_photoreal,
                leonardo_poll_generation,
                _download_first_image,
            )
            prompt_for_img = scene_summary or best_prompt or topic
            gen_id = leonardo_generate_photoreal(
                api_key=api_key,
                prompt=prompt_for_img,
                width=1024,
                height=576,
                preset_style="CINEMATIC",
            )
            data = leonardo_poll_generation(api_key, gen_id)
            img = _download_first_image(data)
            img.save(os.path.join(project_dir, "thumbnail.png"))
    except Exception:
        pass

    # 2) Synthesize audio with XTTS v2
    print("Loading TTS model (XTTS v2)…")
    t0 = time.time()
    tts, device = load_tts_model("tts_models/multilingual/multi-dataset/xtts_v2", None)
    print(f"TTS load time: {time.time() - t0:.2f}s")
    print(f"TTS on {device}")

    print("Chunking text for TTS…")
    t1 = time.time()
    chunks = split_text_to_chunks(story_text, max_chars=600)
    print(f"Chunking time: {time.time() - t1:.2f}s (chunks={len(chunks)})")
    t_synth = time.time()
    audio, sr = synthesize_chunks(
        tts=tts,
        chunks=chunks,
        language="en",
        speaker_wav=voice_path,
        silence_ms=350,
        segments_dir=None,
    )
    print(f"TTS synthesis time: {time.time() - t_synth:.2f}s")

    audio_out = os.path.join(project_dir, "story.wav")
    t2 = time.time()
    write_wav(audio_out, audio, sr)
    print(f"Audio write time: {time.time() - t2:.2f}s")
    print(f"Saved audio -> {audio_out}")

    # 3) Append runtime metadata (do not overwrite early thumbnail scene)
    with open(info_path, "a", encoding="utf-8") as f:
        f.write(f"Voice file: {voice_path}\n")
        f.write(f"LLM model: {model_name}\n")
        f.write("TTS model: tts_models/multilingual/multi-dataset/xtts_v2\n")

    print("All done.")
    print(f"Folder: {project_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


