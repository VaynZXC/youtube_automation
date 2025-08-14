import os
import sys
import time
import argparse
import io
import contextlib
try:
    # Ensure line-buffered stdout for live progress in PowerShell/cmd
    import sys as _sys
    if hasattr(_sys.stdout, "reconfigure"):
        _sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass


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

from ytstory.tts import load_tts_model, synthesize_chunks, write_wav, split_text_to_chunks  # type: ignore
from ytstory.status import read_info, set_stage, get_stage  # type: ignore


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def list_projects(base_dir: str) -> list[str]:
    if not os.path.isdir(base_dir):
        return []
    dirs = [os.path.join(base_dir, d) for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    def _mtime(p: str) -> float:
        try:
            stxt = os.path.join(p, "story.txt")
            if os.path.isfile(stxt):
                return os.path.getmtime(stxt)
            return os.path.getmtime(p)
        except Exception:
            return 0.0
    return sorted(dirs, key=_mtime, reverse=True)


def _is_audio_suspicious(audio_path: str, expected_words: int) -> bool:
    """Consider wav invalid if near-silent or too short for non-trivial text."""
    try:
        import soundfile as sf  # type: ignore
        import numpy as np  # type: ignore
        if not os.path.isfile(audio_path):
            return True
        data, sr = sf.read(audio_path)
        if data.ndim > 1:
            import numpy as _np  # type: ignore
            data = _np.asarray(data, dtype=_np.float32)
            data = data.mean(axis=1)
        dur = (len(data) / float(sr)) if sr else 0.0
        amp = float(np.max(np.abs(data))) if len(data) else 0.0
        # Heuristics: near-silent or implausibly short
        too_short = dur < 10.0 and expected_words > 100
        near_silent = amp < 1e-4
        return too_short or near_silent
    except Exception:
        return False


def needs_tts(project_dir: str) -> bool:
    story_path = os.path.join(project_dir, "story.txt")
    audio_path = os.path.join(project_dir, "story.wav")
    if not os.path.isfile(story_path):
        return False
    if not os.path.isfile(audio_path):
        return True
    # If audio exists but looks broken, allow regeneration
    try:
        info = read_info(project_dir)
        tw = int((info.get("target words") or "0").split()[0])
    except Exception:
        tw = 0
    return _is_audio_suspicious(audio_path, expected_words=max(0, tw))


def synth_tts(tts, text: str, voice_path: str, language: str, silence_ms: int = 200):
    return synthesize_chunks(
        tts=tts,
        chunks=[text],
        language=language,
        speaker_wav=voice_path,
        silence_ms=silence_ms,
        segments_dir=None,
        speaker=None,
    )


def _prefer_wav_voice(voice_path: str | None) -> str | None:
    """Return a valid .wav voice path; ignore non-wav even if provided.

    XTTS is most reliable with WAV conditioning. If the provided path is not
    a .wav or missing, pick the first available .wav from assets/audio/voices.
    """
    try:
        if voice_path and os.path.isfile(voice_path) and voice_path.lower().endswith(".wav"):
            return voice_path
        voices_dir = os.path.join(PROJECT_ROOT, "assets", "audio", "voices")
        # Prefer specific known voices
        preferred = [
            os.path.join(voices_dir, "female1.wav"),
            os.path.join(voices_dir, "male1.wav"),
        ]
        for p in preferred:
            if os.path.isfile(p):
                return p
        # Pick first wav
        candidates = [nm for nm in sorted(os.listdir(voices_dir)) if nm.lower().endswith(".wav")]
        if candidates:
            return os.path.join(voices_dir, candidates[0])
    except Exception:
        pass
    return voice_path if (voice_path and os.path.isfile(voice_path)) else None


def main() -> int:
    ap = argparse.ArgumentParser(description="Queue worker: TTS (root-level)")
    ap.add_argument("--base", default=os.path.join(PROJECT_ROOT, "final"))
    ap.add_argument("--voice", default=None, help="Override voice path; if None, read from info.txt")
    ap.add_argument("--poll", type=float, default=1.0)
    ap.add_argument("--device", default="cuda", choices=[None, "cuda", "cpu"])
    ap.add_argument("--tts_model", default="tts_models/multilingual/multi-dataset/xtts_v2")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--block_words", type=int, default=160, help="Words per TTS chunk")
    ap.add_argument("--silence_ms", type=int, default=150, help="Silence between chunks (ms)")
    ap.add_argument("--lang", default="en", help="TTS language (e.g., ru, en, es)")
    ap.add_argument("--fast_latents", action="store_true", help="Try fast XTTS latents path (experimental)")
    ap.add_argument("--max_chars", type=int, default=220, help="Max characters per chunk (<=250 is safest for XTTS)")
    ap.add_argument("--force", action="store_true", help="Regenerate even if story.wav exists")
    args = ap.parse_args()

    processed = 0
    # Create global TTS activity lock to signal render worker to avoid GPU filters
    lock_path = os.path.join(PROJECT_ROOT, "final", "_tts_active.lock")
    try:
        os.makedirs(os.path.dirname(lock_path), exist_ok=True)
        with open(lock_path, "w", encoding="utf-8") as _f:
            _f.write("active\n")
    except Exception:
        pass
    try:
        import atexit  # type: ignore
        atexit.register(lambda: (os.path.isfile(lock_path) and os.remove(lock_path)))
    except Exception:
        pass
    # suppress library prints during model load
    with contextlib.redirect_stdout(io.StringIO()):
        with contextlib.redirect_stderr(io.StringIO()):
            tts, _dev = load_tts_model(args.tts_model, args.device)

    while args.limit is None or processed < args.limit:
        found_any = False
        for proj in list_projects(args.base):
            if args.force or needs_tts(proj):
                found_any = True
                story_txt = os.path.join(proj, "story.txt")
                audio_out = os.path.join(proj, "story.wav")
                # mark processing
                try:
                    set_stage(proj, "tts", "processing")
                except Exception:
                    pass

                # pick voice: CLI override > info.txt > default
                voice_path = args.voice
                if not voice_path:
                    meta = read_info(proj)
                    voice_path = meta.get("voice")
                voice_path = _prefer_wav_voice(voice_path)

                # single-line dynamic status (no library spam)
                text = read_text(story_txt)
                words = text.split()
                total = len(words)
                # Безопасное для XTTS разбиение по символам с сохранением предложений
                blocks = split_text_to_chunks(text, max_chars=max(80, int(args.max_chars))) or [text]

                done_words = 0
                last_len = 0
                audio_total = []
                sr_last = 24000

                t_tts_start = time.time()
                # Try fast-path with latents reuse (XTTS native) when enabled and blocks > 1
                if args.fast_latents and len(blocks) > 1:
                    try:
                        from ytstory.tts import synthesize_chunks_reuse_latents  # type: ignore
                        # suppress internal prints
                        a_fast, sr_fast = synthesize_chunks_reuse_latents(tts, blocks, args.lang, voice_path, args.silence_ms)
                        audio_total = [a_fast]
                        sr_last = sr_fast
                        done_words = total
                        pct = 100
                        total_blocks = max(1, len(blocks))
                        line = (
                            f"Using model: {os.path.basename(args.tts_model).split(':')[0]} | on {_dev} | "
                            f"[tts] {os.path.basename(proj)} {done_words}/{total} ({pct}%) [TTS] Chunk {total_blocks}/{total_blocks}"
                        )
                        print("\r" + line, end="", flush=True)
                        last_len = len(line)
                        blocks = []  # skip per-chunk loop
                    except Exception:
                        pass

                interrupted = False
                for idx, blk in enumerate(blocks):
                    # silence internal prints for each chunk
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            with contextlib.redirect_stderr(io.StringIO()):
                                a, sr = synth_tts(tts, blk, voice_path, args.lang, args.silence_ms)
                    except KeyboardInterrupt:
                        interrupted = True
                        break
                    audio_total.append(a)
                    sr_last = sr
                    done_words = min(total, done_words + len(blk.split()))
                    pct = int((done_words / max(1, total)) * 100)
                    # ETA / elapsed
                    elapsed = time.time() - t_tts_start
                    # простая оценка по прогрессу слов (более стабильна, чем по чанкам)
                    progress = max(1, done_words) / max(1, total)
                    eta = (elapsed / progress) - elapsed if progress < 0.999 else 0.0
                    def _fmt(s):
                        m, s = divmod(int(s), 60)
                        h, m = divmod(m, 60)
                        return f"{h:02d}:{m:02d}:{s:02d}"
                    elapsed_s = _fmt(elapsed)
                    eta_s = _fmt(max(0, eta))
                    line = (
                        f"Using model: {os.path.basename(args.tts_model).split(':')[0]} | on {_dev} | "
                        f"[tts] {os.path.basename(proj)} {done_words}/{total} ({pct}%) [TTS] Chunk {idx+1}/{len(blocks)} "
                        f"| {elapsed_s} | {eta_s}"
                    )
                    pad = " " * max(0, last_len - len(line))
                    print("\r" + line + pad, end="", flush=True)
                    last_len = len(line)

                if interrupted:
                    # finalize progress line and continue to write partial audio
                    try:
                        print()
                    except Exception:
                        pass

                # очистка строки прогресса
                if last_len:
                    print("\r" + " " * last_len + "\r", end="", flush=True)

                # склейка аудио
                import numpy as np  # локальный импорт, чтобы не засорять глобалы
                if audio_total:
                    audio_concat = np.concatenate(audio_total, dtype=np.float32)
                else:
                    audio_concat = np.zeros(1, dtype=np.float32)

                write_wav(audio_out, audio_concat, sr_last)
                t_tts_end = time.time()
                # single-line mode: не печатаем отдельные сводки времени/RTF
                # append voice info for render stage
                try:
                    from ytstory.status import write_info  # lazy import
                    if voice_path:
                        write_info(proj, {"voice file": voice_path})
                except Exception:
                    pass
                # mark complete
                try:
                    set_stage(proj, "tts", "complete")
                except Exception:
                    pass
                print(f"[tts-worker] done: {audio_out}")
                processed += 1
                if args.limit is not None and processed >= args.limit:
                    break
        if not found_any:
            time.sleep(args.poll)

    print("[tts-worker] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

