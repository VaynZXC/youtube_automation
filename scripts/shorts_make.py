import os
import sys
import argparse
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
for p in (PROJECT_ROOT, SRC_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from ytstory.shorts import generate_hooked_short  # type: ignore
from ytstory.tts import load_tts_model, synthesize_chunks, write_wav  # type: ignore
from make_full_video import find_next_project_dir, parse_color  # type: ignore


def main() -> int:
    ap = argparse.ArgumentParser(description="Create a 60s hooked short (story->TTS->vertical video)")
    ap.add_argument("--topic", default="A secret message I found on an old cassette")
    ap.add_argument("--words", type=int, default=160, help="Target words (~60s)")
    ap.add_argument("--voice", default=None, help="Speaker reference wav/mp3")
    ap.add_argument("--effect", default=os.path.join(PROJECT_ROOT, "assets", "effects", "vintage.mp4"))
    ap.add_argument("--background", default=os.path.join(PROJECT_ROOT, "assets", "videos", "walking", "1", "1.mp4"))
    ap.add_argument("--font", default=os.path.join(PROJECT_ROOT, "assets", "fonts", "Impact.ttf"))
    ap.add_argument("--color", default="#8000E4")
    ap.add_argument("--device", default="cuda", choices=[None, "cuda", "cpu"])
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--no_subs", action="store_true", help="Skip ASS subtitles (faster)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    project_dir = find_next_project_dir(base_dir=os.path.join(PROJECT_ROOT, "final"), prefix="project")
    os.makedirs(project_dir, exist_ok=True)

    # 1) Story
    t0 = time.time()
    story = generate_hooked_short(args.topic, target_words=args.words)
    story_txt = os.path.join(project_dir, "story.txt")
    with open(story_txt, "w", encoding="utf-8") as f:
        f.write(story)

    # 2) TTS
    model = "tts_models/multilingual/multi-dataset/xtts_v2"
    tts, _dev = load_tts_model(model, args.device)
    audio, sr = synthesize_chunks(tts, [story], language="en", speaker_wav=args.voice, silence_ms=120)
    wav_path = os.path.join(project_dir, "story.wav")
    write_wav(wav_path, audio, sr)

    # 3) Optional ASS from full pipeline (animated path in ffmpeg in shorts_render)
    ass_path = None
    if not args.no_subs:
        # Reuse make_full_video helpers to build ASS quickly
        from make_full_video import write_ass_from_whisper  # type: ignore
        ass_path = os.path.join(project_dir, "subs.ass")
        write_ass_from_whisper(
            audio_path=wav_path,
            ass_path=ass_path,
            font_path=args.font,
            font_size=60,
            primary_rgb=(255, 255, 255),
            secondary_rgb=parse_color(args.color),
            outline_rgb=(0, 0, 0),
            align=2,
            play_res_x=1080,
            play_res_y=1920,
            model_size="tiny",
        )

    # 4) Vertical render
    out_path = os.path.join(project_dir, "shorts.mp4")
    from scripts.shorts_render import render_vertical  # type: ignore
    render_vertical(
        audio_path=wav_path,
        background_path=args.background,
        effect_path=args.effect,
        ass_path=ass_path,
        output_path=out_path,
        duration_sec=args.duration,
        mirror_bg=False,
        mirror_eff=False,
        zoom_bg=1.02,
        zoom_eff=1.01,
        quiet=args.quiet,
    )

    print(f"[shorts-make] done: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


