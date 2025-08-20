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
# Ensure local caches for models in project .cache even if installer wasn't run in this shell
try:
    _cache_dir = os.path.join(PROJECT_ROOT, ".cache")
    os.makedirs(_cache_dir, exist_ok=True)
    os.environ.setdefault("HF_HOME", _cache_dir)
    os.environ.setdefault("XDG_CACHE_HOME", _cache_dir)
except Exception:
    pass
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


def synth_tts(tts, text: str, voice_path: str | None, language: str, silence_ms: int = 200, speaker_name: str | None = None):
    return synthesize_chunks(
        tts=tts,
        chunks=[text],
        language=language,
        speaker_wav=voice_path,
        silence_ms=silence_ms,
        segments_dir=None,
        speaker=speaker_name,
    )


def _prefer_wav_voice(voice_path: str | None) -> str | None:
    """Return given path if exists; prefer WAV if both exist for the same stem.

    Avoid hardcoding female1 fallback. If the provided path is missing or invalid,
    try to pick the first available WAV from voices directory; otherwise any audio.
    """
    try:
        # Normalize relative paths against project root
        if voice_path and not os.path.isabs(voice_path):
            cand = os.path.join(PROJECT_ROOT, voice_path)
            if os.path.isfile(cand):
                voice_path = cand
        if voice_path and os.path.isfile(voice_path):
            # If mp3 provided but corresponding wav with same stem exists, prefer wav
            if voice_path.lower().endswith(".mp3"):
                stem, _ = os.path.splitext(voice_path)
                alt_wav = stem + ".wav"
                if os.path.isfile(alt_wav):
                    return alt_wav
            return voice_path
        voices_dir = os.path.join(PROJECT_ROOT, "assets", "audio", "voices")
        wavs = [os.path.join(voices_dir, nm) for nm in sorted(os.listdir(voices_dir)) if nm.lower().endswith(".wav")]
        if wavs:
            return wavs[0]
        # Any audio as last resort
        any_audio = [
            os.path.join(voices_dir, nm)
            for nm in sorted(os.listdir(voices_dir))
            if nm.lower().endswith((".wav", ".mp3", ".flac", ".m4a", ".ogg"))
        ]
        if any_audio:
            return any_audio[0]
    except Exception:
        pass
    return None


def _pick_voice_for_gender(gender: str | None) -> str | None:
    """Choose the best matching reference voice file for the narrator gender.

    Walks assets/audio/voices recursively and scores candidates:
    - Prefer .wav over other formats
    - +3 if parent folder name equals gender (male/female)
    - +2 if filename contains gender tokens (male/man/m_/m-/ _m /boy; female/woman/f_/f-/ _f /girl)
    - +1 if any path component contains a gender token
    Highest score wins; ties resolved by alphabetical path.
    """
    try:
        voices_root = os.path.join(PROJECT_ROOT, "assets", "audio", "voices")
        g = (gender or "").strip().lower()
        if g not in ("male", "female"):
            g = None

        allowed_exts = (".wav", ".mp3", ".flac", ".m4a", ".ogg")
        pref_ext_bonus = {".wav": 2, ".mp3": 1, ".flac": 1, ".m4a": 1, ".ogg": 1}

        if g == "male":
            toks = ["male", "man", "m_", "m-", "_m", "boy"]
        elif g == "female":
            toks = ["female", "woman", "f_", "f-", "_f", "girl"]
        else:
            toks = []

        candidates: list[str] = []
        for root, _dirs, files in os.walk(voices_root):
            for nm in files:
                if nm.lower().endswith(allowed_exts):
                    full = os.path.join(root, nm)
                    if os.path.isfile(full):
                        candidates.append(full)

        if not candidates:
            return None

        def _component_tokens(path: str) -> list[str]:
            try:
                rel = os.path.relpath(path, voices_root).lower()
            except Exception:
                rel = path.lower()
            return [p for p in rel.replace("\\", "/").split("/") if p]

        def _score(path: str) -> tuple[int, str]:
            # extension preference
            ext = os.path.splitext(path)[1].lower()
            score = pref_ext_bonus.get(ext, 0)
            if g:
                parts = _component_tokens(path)
                parent = parts[-2] if len(parts) >= 2 else ""
                base = os.path.basename(path).lower()
                # folder exact match
                if parent == g:
                    score += 3
                # filename token match
                if any(tok in base for tok in toks):
                    score += 2
                # any path component contains token
                if any(any(tok in comp for tok in toks) for comp in parts):
                    score += 1
            # tie-breaker: alphabetical path
            return (score, path.lower())

        best = max(candidates, key=_score)
        return best
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Queue worker: TTS (root-level)")
    ap.add_argument("--base", default=os.path.join(PROJECT_ROOT, "final"))
    ap.add_argument("--voice", default=None, help="Override voice path; if None, read from info.txt")
    ap.add_argument("--poll", type=float, default=1.0)
    ap.add_argument("--device", default=None, choices=[None, "cuda", "cpu"], help="Device: cuda/cpu; default auto-detect")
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
    stop_requested = False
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
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            with contextlib.redirect_stderr(io.StringIO()):
                tts, _dev = load_tts_model(args.tts_model, args.device)
    except Exception as e:
        # print a concise, actionable error and exit
        dev = (args.device or "auto")
        print(f"[tts-worker] Failed to load TTS model '{args.tts_model}' on device '{dev}'.")
        print("Hint: ensure dependencies are installed: 'pip install TTS soundfile'.")
        print(f"Underlying error: {e}")
        return 1

    # Discover a default built-in speaker id (if available) for multi-speaker models
    default_speaker: str | None = None
    try:
        # TTS.api exposes .speakers sometimes
        spk = getattr(tts, "speakers", None)
        if isinstance(spk, (list, tuple)) and spk:
            default_speaker = str(spk[0])
        else:
            sm = getattr(tts, "synthesizer", None)
            mgr = getattr(sm, "speaker_manager", None)
            speakers = getattr(mgr, "speakers", None)
            if isinstance(speakers, dict) and speakers:
                default_speaker = next(iter(speakers.keys()))
    except Exception:
        default_speaker = None

    while (args.limit is None or processed < args.limit) and (not stop_requested):
        found_any = False
        for proj in list_projects(args.base):
            if stop_requested:
                break
            if args.force or needs_tts(proj):
                found_any = True
                story_txt = os.path.join(proj, "story.txt")
                audio_out = os.path.join(proj, "story.wav")
                # mark processing
                try:
                    set_stage(proj, "tts", "processing")
                except Exception:
                    pass

                # pick voice: CLI override > narrator-based selection > legacy info.txt voice > directory default
                voice_path = args.voice
                meta = read_info(proj)
                narrator = (meta.get("narrator") or "").strip().lower()
                if not voice_path:
                    voice_path = _pick_voice_for_gender(narrator)
                if not voice_path:
                    # legacy compatibility: use voice from info.txt if present
                    legacy = meta.get("voice")
                    voice_path = _prefer_wav_voice(legacy)
                if not voice_path:
                    # final fallback: any voice in directory
                    voice_path = _prefer_wav_voice(None)

                # If narrator is set but selected voice path indicates opposite gender, try to re-pick once
                def _guess_gender_from_path(p: str | None) -> str | None:
                    if not p:
                        return None
                    low = p.lower()
                    if any(tok in low for tok in ["female", "woman", "f_", "f-", "_f", "girl"]):
                        return "female"
                    if any(tok in low for tok in ["male", "man", "m_", "m-", "_m", "boy"]):
                        return "male"
                    # parent folder hint
                    parts = low.replace("\\", "/").split("/")
                    if "female" in parts:
                        return "female"
                    if "male" in parts:
                        return "male"
                    return None

                sel_g = _guess_gender_from_path(voice_path)
                force_preset = None
                if narrator in ("male", "female") and sel_g and sel_g != narrator:
                    repick = _pick_voice_for_gender(narrator)
                    if repick:
                        voice_path = repick
                        sel_g = _guess_gender_from_path(voice_path)
                    if not repick or sel_g != narrator:
                        # no suitable reference voice found -> use preset speaker matching narrator
                        voice_path = None
                        force_preset = ("male-en-5" if narrator == "male" else "female-en-5")
                # Do not use preset speakers for XTTS v2 (not available by default)
                force_preset = None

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
                    if not blk.strip():
                        continue
                    # silence internal prints for each chunk
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            with contextlib.redirect_stderr(io.StringIO()):
                                # Prefer reference voice; otherwise fall back to the first available built-in speaker id
                                fallback_spk = None if voice_path else default_speaker
                                a, sr = synth_tts(tts, blk, voice_path, args.lang, args.silence_ms, fallback_spk)
                        # if near-silent chunk, retry with preset speaker (robust fallback)
                        try:
                            import numpy as _np
                            amp = float(_np.max(_np.abs(a))) if getattr(a, "__len__", None) and len(a) else 0.0
                            too_quiet = amp < 1e-4
                        except Exception:
                            too_quiet = False
                        if too_quiet:
                            with contextlib.redirect_stdout(io.StringIO()):
                                with contextlib.redirect_stderr(io.StringIO()):
                                    # Retry without reference but with default speaker id if available
                                    a, sr = synth_tts(tts, blk, None, args.lang, args.silence_ms, default_speaker)
                    except KeyboardInterrupt:
                        interrupted = True
                        stop_requested = True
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
                    else:
                        # If we used preset speaker, record it in info
                        if narrator in ("male", "female"):
                            write_info(proj, {"voice file": f"preset:{'male-en-5' if narrator == 'male' else 'female-en-5'}"})
                except Exception:
                    pass
                # mark complete
                try:
                    set_stage(proj, "tts", "complete")
                except Exception:
                    pass
                print(f"[tts-worker] done: {audio_out}")
                processed += 1
                if (args.limit is not None and processed >= args.limit) or stop_requested:
                    break
        if not found_any:
            time.sleep(args.poll)

    print("[tts-worker] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

