import argparse
import os
import sys
from typing import List

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from ytstory.tts import split_text_to_chunks, load_tts_model, synthesize_chunks, write_wav


from typing import Optional


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Synthesize local TTS audio from story/story_draft.txt using XTTS v2 (Coqui TTS)"
    )
    parser.add_argument(
        "--in",
        dest="input_path",
        default=os.path.join("story", "story_draft.txt"),
        help="Input text file (UTF-8)",
    )
    parser.add_argument(
        "--out",
        dest="output_path",
        default=os.path.join("assets", "audio", "story_draft.wav"),
        help="Output WAV path",
    )
    parser.add_argument(
        "--model",
        default="tts_models/multilingual/multi-dataset/xtts_v2",
        help="Coqui TTS model name",
    )
    parser.add_argument(
        "--lang",
        default="ru",
        help="Language code (e.g., ru, en, es)",
    )
    parser.add_argument(
        "--speaker_wav",
        default=None,
        help="Optional reference WAV/MP3 path for voice cloning",
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=[None, "cpu", "cuda"],
        help="Force device (default: auto)",
    )
    parser.add_argument(
        "--max_chars",
        type=int,
        default=600,
        help="Max characters per chunk",
    )
    parser.add_argument(
        "--silence_ms",
        type=int,
        default=350,
        help="Silence between chunks in ms",
    )
    parser.add_argument(
        "--segments_dir",
        type=str,
        default=None,
        help="Optional directory to save per-chunk WAV segments",
    )
    parser.add_argument(
        "--speaker",
        type=str,
        default="female-en-5",
        help="Optional preset speaker name (XTTS v2). Ignored if --speaker_wav is set.",
    )

    args = parser.parse_args()

    if not os.path.exists(args.input_path):
        raise SystemExit(f"Input not found: {args.input_path}")

    with open(args.input_path, "r", encoding="utf-8") as f:
        text = f.read()

    if not text.strip():
        raise SystemExit("Input file is empty.")

    print("Loading TTS model…")
    tts, device = load_tts_model(args.model, args.device)
    print(f"Model ready on {device}")

    print("Chunking text…")
    chunks = split_text_to_chunks(text, max_chars=args.max_chars)
    print(f"Chunks: {len(chunks)}")

    print("Synthesizing… this can take a while on CPU")
    audio, sr = synthesize_chunks(
        tts,
        chunks,
        language=args.lang,
        speaker_wav=args.speaker_wav,
        silence_ms=args.silence_ms,
        segments_dir=args.segments_dir,
        speaker=(None if args.speaker_wav else args.speaker),
    )

    print(f"Writing WAV → {args.output_path}")
    write_wav(args.output_path, audio, sr)
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())