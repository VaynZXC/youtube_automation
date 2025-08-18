import os
import sys
import argparse


def _default_model() -> str:
    try:
        import torch  # type: ignore
        return "large-v3" if getattr(torch, "cuda", None) and torch.cuda.is_available() else "small.en"
    except Exception:
        return "small.en"


def _norm_out_path(input_path: str, out: str | None, outdir: str | None) -> str:
    base = os.path.splitext(os.path.basename(input_path))[0]
    if out:
        return os.path.abspath(out)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        return os.path.abspath(os.path.join(outdir, f"{base}.txt"))
    return os.path.abspath(os.path.join(os.path.dirname(input_path), f"{base}.txt"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Transcribe a local video/audio file to plain text using Whisper")
    ap.add_argument("--input", required=True, help="Path to local video/audio file (mp4/mov/mkv/mp3/wav/etc.)")
    ap.add_argument("--out", default=None, help="Output .txt file path (default: alongside input)")
    ap.add_argument("--outdir", default=None, help="Output folder (ignored if --out is set)")
    ap.add_argument("--model", default=None, help="Whisper model (default: large-v3 if GPU else small.en)")
    ap.add_argument("--language", default=None, help="Force language code (e.g., en, ru). If omitted, auto-detect")
    ap.add_argument("--task", default="transcribe", choices=["transcribe", "translate"], help="ASR task")
    ap.add_argument("--timestamps", action="store_true", help="Also write per-segment timestamps above text")
    args = ap.parse_args()

    src = os.path.abspath(args.input)
    if not os.path.isfile(src):
        raise SystemExit(f"Input file not found: {src}")

    out_path = _norm_out_path(src, args.out, args.outdir)

    try:
        import whisper  # type: ignore
    except Exception as e:
        raise SystemExit(
            "Whisper is not installed. Install with: pip install -U openai-whisper\n" + str(e)
        )

    model_name = args.model or _default_model()
    print(f"Loading Whisper model: {model_name}")
    model = whisper.load_model(model_name)

    # CPU path needs fp16=False to avoid NaNs
    try:
        import torch  # type: ignore
        fp16 = bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
    except Exception:
        fp16 = False

    print(f"Transcribing: {src}")
    result = model.transcribe(
        src,
        task=args.task,
        language=args.language,
        fp16=fp16,
        verbose=False,
    )

    text = (result.get("text") or "").strip()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    if not args.timestamps:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text + ("\n" if text and not text.endswith("\n") else ""))
    else:
        def _fmt_ts(t: float | int | None) -> str:
            try:
                v = float(t or 0)
            except Exception:
                v = 0.0
            h = int(v // 3600)
            m = int((v % 3600) // 60)
            s = v % 60
            return f"{h:02d}:{m:02d}:{s:06.3f}"

        segs = result.get("segments") or []
        with open(out_path, "w", encoding="utf-8") as f:
            for seg in segs:
                s = _fmt_ts(seg.get("start"))
                e = _fmt_ts(seg.get("end"))
                line = str(seg.get("text") or "").strip()
                if line:
                    f.write(f"[{s} - {e}]\n{line}\n\n")
            if text and not args.timestamps:
                f.write(text + ("\n" if not text.endswith("\n") else ""))

    print(f"Saved transcript -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


