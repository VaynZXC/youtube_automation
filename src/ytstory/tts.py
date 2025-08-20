import os
import re
from typing import Iterable, List, Optional, Tuple
import multiprocessing as mp

import numpy as np
import soundfile as sf
import contextlib


def split_text_to_chunks(text: str, max_chars: int = 600) -> List[str]:
    """Split long text into moderately sized chunks for TTS.

    Strategy:
    - Split by double newlines into paragraphs
    - For each paragraph, split by sentence boundaries
    - Greedily pack sentences into chunks up to max_chars
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    sentence_pattern = re.compile(r"(?<=[.!?…])\s+")

    chunks: List[str] = []
    for para in paragraphs:
        sentences = re.split(sentence_pattern, para)
        buffer: List[str] = []
        current_len = 0
        for sent in sentences:
            s = sent.strip()
            if not s:
                continue
            if current_len + len(s) + 1 > max_chars:
                if buffer:
                    chunks.append(" ".join(buffer))
                buffer = [s]
                current_len = len(s)
            else:
                buffer.append(s)
                current_len += len(s) + 1
        if buffer:
            chunks.append(" ".join(buffer))

    # Fallback if no paragraphs found
    if not chunks and text.strip():
        chunks = [text.strip()]

    return chunks


def ensure_dir(path: str) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)


def load_tts_model(model_name: str, device: Optional[str] = None):
    import os as _os_env
    # Force local caches for HF/Coqui even if parent didn't set
    try:
        _repo_root = _os_env.path.abspath(_os_env.path.join(_os_env.path.dirname(__file__), os.pardir, os.pardir))
        _cache_dir = _os_env.path.join(_repo_root, ".cache")
        _os_env.makedirs(_cache_dir, exist_ok=True)
        _os_env.environ.setdefault("HF_HOME", _cache_dir)
        _os_env.environ.setdefault("XDG_CACHE_HOME", _cache_dir)
    except Exception:
        pass
    # Allowlist XTTS classes and patch TTS.utils.io.load_fsspec to force weights_only=False (avoid torch.load recursion)
    try:
        import torch  # type: ignore
        try:
            from torch.serialization import add_safe_globals  # type: ignore
            from TTS.tts.configs.xtts_config import XttsConfig  # type: ignore
            from TTS.tts.models.xtts import XttsAudioConfig  # type: ignore
            try:
                add_safe_globals([XttsConfig, XttsAudioConfig])
            except Exception:
                pass
        except Exception:
            pass
        try:
            import TTS.utils.io as _tts_io  # type: ignore
            if not getattr(_tts_io.load_fsspec, "_ytstory_patched", False):
                _orig_lf = _tts_io.load_fsspec
                def _patched_load_fsspec(path, map_location=None, **kwargs):  # type: ignore
                    try:
                        import fsspec  # type: ignore
                        with fsspec.open(path, "rb") as fh:  # type: ignore
                            return torch.load(fh, map_location=map_location, weights_only=False)
                    except Exception:
                        with open(path, "rb") as fh2:
                            return torch.load(fh2, map_location=map_location, weights_only=False)
                setattr(_patched_load_fsspec, "_ytstory_patched", True)  # type: ignore[attr-defined]
                _tts_io.load_fsspec = _patched_load_fsspec  # type: ignore
        except Exception:
            pass
    except Exception:
        pass
    from TTS.api import TTS  # Lazy import to speed up CLI help
    import torch

    # Allowlist XTTS config class for torch.load with weights_only=True (PyTorch >= 2.6)
    try:  # PyTorch 2.6+
        from torch.serialization import add_safe_globals  # type: ignore
        # Known XTTS classes referenced during checkpoint load
        from TTS.tts.configs.xtts_config import XttsConfig  # type: ignore
        from TTS.tts.models.xtts import XttsAudioConfig  # type: ignore

        try:
            add_safe_globals([XttsConfig, XttsAudioConfig])  # allowlist trusted classes
        except Exception:
            pass
    except Exception:
        # Older torch versions
        pass

    # Fallback: force torch.load to default to weights_only=False for third-party loaders
    try:
        _orig_torch_load = torch.load

        def _patched_torch_load(*args, **kwargs):  # type: ignore
            if "weights_only" not in kwargs:
                kwargs["weights_only"] = False
            return _orig_torch_load(*args, **kwargs)

        torch.load = _patched_torch_load  # type: ignore[assignment]
    except Exception:
        pass

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tts = TTS(model_name).to(device)
    return tts, device


def synthesize_chunks(
    tts,
    chunks: Iterable[str],
    language: Optional[str],
    speaker_wav: Optional[str] = None,
    silence_ms: int = 350,
    segments_dir: Optional[str] = None,
    speaker: Optional[str] = None,
) -> Tuple[np.ndarray, int]:
    """Synthesize a sequence of text chunks and return concatenated waveform.

    Returns (audio_float32, sample_rate)
    """
    # XTTS v2 default output sample rate
    try:
        sample_rate = int(getattr(tts, "synthesizer").output_sample_rate)  # type: ignore[attr-defined]
    except Exception:
        sample_rate = 24000

    silence = np.zeros(int(sample_rate * (silence_ms / 1000.0)), dtype=np.float32)
    # Ensure a sane default language for multilingual models
    effective_language: Optional[str] = language or "en"
    pieces: List[np.ndarray] = []

    # Ensure segments directory exists if requested
    if segments_dir:
        os.makedirs(segments_dir, exist_ok=True)

    chunks_list = list(chunks)
    total = len(chunks_list)

    # Validate reference voice path early; if missing or unreadable, fall back to no speaker_wav
    speaker_wav_path: Optional[str] = speaker_wav
    try:
        if speaker_wav_path:
            p = speaker_wav_path
            if not os.path.isabs(p):
                p = os.path.join(os.getcwd(), p)
            if not os.path.isfile(p):
                speaker_wav_path = None
            else:
                speaker_wav_path = p
    except Exception:
        speaker_wav_path = None

    for idx, chunk in enumerate(chunks_list, start=1):
        # Build kwargs depending on availability
        tts_kwargs = {"text": chunk}
        if effective_language is not None:
            tts_kwargs["language"] = effective_language
        if speaker_wav_path:
            tts_kwargs["speaker_wav"] = speaker_wav_path
        if speaker:
            tts_kwargs["speaker"] = speaker

        # Robust call with targeted fallbacks depending on error message
        for attempt in range(4):
            try:
                wav_any = tts.tts(**tts_kwargs)  # type: ignore[no-any-return]
                break
            except Exception as e:  # noqa: BLE001 - we analyze message to decide fallbacks
                msg = str(e).lower()
                # Unexpected kw 'language' => drop it (single-language models)
                if ("unexpected keyword" in msg or "got an unexpected keyword" in msg) and "language" in msg:
                    tts_kwargs.pop("language", None)
                    continue
                # Model requires language => ensure it is present and default to 'en'
                if ("no `language` is provided" in msg) or ("language" in msg and "provide" in msg and "multi" in msg):
                    tts_kwargs["language"] = effective_language or "en"
                    continue
                # Issues with speaker reference => drop speaker_wav and retry
                if ("invalid file" in msg or "soundfile" in msg or "torchaudio" in msg) and ("speaker_wav" in tts_kwargs):
                    tts_kwargs.pop("speaker_wav", None)
                    continue
                # Final generic fallbacks
                try:
                    wav_any = tts.tts(text=chunk, language=effective_language)
                    break
                except Exception:
                    try:
                        wav_any = tts.tts(text=chunk)
                        break
                    except Exception:
                        wav_any = np.zeros(1, dtype=np.float32)
                        break
        # Convert and validate waveform
        wav = np.asarray(wav_any, dtype=np.float32).flatten()
        # If returned audio is empty or near-silent, try fallbacks to avoid silent outputs
        try:
            too_short = wav.size < int(sample_rate * 0.05)
            near_silent = (np.max(np.abs(wav)) if wav.size else 0.0) < 1e-4
        except Exception:
            too_short, near_silent = False, False
        if too_short or near_silent:
            # 1) drop speaker and retry
            try:
                wav_any = tts.tts(text=chunk, language=language)
                wav = np.asarray(wav_any, dtype=np.float32).flatten()
            except Exception:
                wav = wav
            try:
                too_short = wav.size < int(sample_rate * 0.05)
                near_silent = (np.max(np.abs(wav)) if wav.size else 0.0) < 1e-4
            except Exception:
                too_short, near_silent = False, False
        if too_short or near_silent:
            # 2) drop language as well (some checkpoints ignore it)
            try:
                wav_any = tts.tts(text=chunk)
                wav = np.asarray(wav_any, dtype=np.float32).flatten()
            except Exception:
                pass
        # Ensure float32 mono (post fallback)
        wav = np.asarray(wav, dtype=np.float32).flatten()
        if segments_dir:
            seg_path = os.path.join(segments_dir, f"{idx:03d}.wav")
            sf.write(seg_path, wav, samplerate=sample_rate, subtype="PCM_16")
        pieces.append(wav)
        pieces.append(silence.copy())

    # no console prints here; caller handles progress
    if pieces:
        audio = np.concatenate(pieces, dtype=np.float32)
    else:
        audio = np.zeros(1, dtype=np.float32)
    return audio, sample_rate


def synthesize_chunks_reuse_latents(
    tts,
    chunks: Iterable[str],
    language: Optional[str],
    speaker_wav: Optional[str],
    silence_ms: int = 350,
) -> Tuple[np.ndarray, int]:
    """Faster XTTS path: reuse precomputed speaker latents across chunks.

    Falls back to synthesize_chunks if native latents API is unavailable.
    """
    # Try to access underlying XTTS model
    try:
        synth = getattr(tts, "synthesizer")
        tts_model = getattr(synth, "tts_model")
    except Exception:
        # Fallback to regular API
        return synthesize_chunks(tts, chunks, language, speaker_wav, silence_ms, None, None)

    # Determine samplerate
    try:
        sample_rate = int(getattr(synth, "output_sample_rate"))
    except Exception:
        sample_rate = 24000

    # Prepare silence buffer
    silence = np.zeros(int(sample_rate * (silence_ms / 1000.0)), dtype=np.float32)

    # Compute speaker latents once
    gpt_cond_latent = None
    speaker_embedding = None
    try:
        if speaker_wav:
            # Xtts.get_conditioning_latents expects list of paths
            gpt_cond_latent, speaker_embedding = tts_model.get_conditioning_latents(audio_path=[speaker_wav])
    except Exception:
        # If this fails, fallback
        return synthesize_chunks(tts, chunks, language, speaker_wav, silence_ms, None, None)

    # Synthesize per chunk with reused latents
    pieces: List[np.ndarray] = []
    chunks_list = list(chunks)
    total = len(chunks_list)

    # Guard torch autocast and inference mode if available
    try:
        import torch  # type: ignore
    except Exception:
        torch = None  # type: ignore

    for idx, chunk in enumerate(chunks_list, start=1):
        print(f"[TTS] Chunk {idx}/{total} …")
        if not chunk:
            continue
        # Run model.inference(text, lang, latents)
        try:
            if torch is not None:
                with contextlib.ExitStack() as stack:
                    stack.enter_context(torch.inference_mode())  # type: ignore
                    out = tts_model.inference(
                        chunk,
                        language or "en",
                        gpt_cond_latent,
                        speaker_embedding,
                        temperature=0.7,
                    )
            else:
                out = tts_model.inference(
                    chunk,
                    language or "en",
                    gpt_cond_latent,
                    speaker_embedding,
                    temperature=0.7,
                )
            wav = np.asarray(out["wav"], dtype=np.float32).flatten()
        except Exception:
            # Fallback to high-level API for this chunk
            try:
                wav = np.asarray(tts.tts(text=chunk, language=language, speaker_wav=speaker_wav), dtype=np.float32).flatten()
            except Exception:
                wav = np.zeros(1, dtype=np.float32)
        pieces.append(wav)
        pieces.append(silence.copy())

    if pieces:
        audio = np.concatenate(pieces, dtype=np.float32)
    else:
        audio = np.zeros(1, dtype=np.float32)
    return audio, sample_rate


def write_wav(file_path: str, audio: np.ndarray, sample_rate: int) -> None:
    ensure_dir(file_path)
    sf.write(file_path, audio, samplerate=sample_rate, subtype="PCM_16")



# ==== Parallel CPU synthesis (multi-process) ==================================
def _synthesize_worker(args: Tuple[str, List[str], Optional[str], Optional[str], int]) -> Tuple[np.ndarray, int]:
    model_name, sub_chunks, language, speaker_wav, silence_ms = args
    tts, _device = load_tts_model(model_name, "cpu")
    audio, sr = synthesize_chunks(
        tts=tts,
        chunks=sub_chunks,
        language=language,
        speaker_wav=speaker_wav,
        silence_ms=silence_ms,
        segments_dir=None,
        speaker=None,
    )
    return audio, sr


def synthesize_chunks_parallel(
    model_name: str,
    chunks: Iterable[str],
    language: Optional[str],
    speaker_wav: Optional[str] = None,
    silence_ms: int = 350,
    num_workers: int = 2,
) -> Tuple[np.ndarray, int]:
    chunks_list = list(chunks)
    if num_workers <= 1 or len(chunks_list) <= 1:
        # Fallback: single process
        tts, _device = load_tts_model(model_name, "cpu")
        return synthesize_chunks(tts, chunks_list, language, speaker_wav, silence_ms, None, None)

    # Split into contiguous shards
    shard_size = (len(chunks_list) + num_workers - 1) // num_workers
    tasks: List[Tuple[str, List[str], Optional[str], Optional[str], int]] = []
    for i in range(0, len(chunks_list), shard_size):
        sub = chunks_list[i : i + shard_size]
        tasks.append((model_name, sub, language, speaker_wav, silence_ms))

    ctx = mp.get_context("spawn")
    results: List[Tuple[np.ndarray, int]] = []
    with ctx.Pool(processes=min(num_workers, len(tasks))) as pool:
        results = pool.map(_synthesize_worker, tasks)

    # Concatenate in original order of shards
    sample_rate = results[0][1] if results else 24000
    pieces: List[np.ndarray] = []
    for audio, _sr in results:
        pieces.append(audio)
    audio_concat = np.concatenate(pieces, dtype=np.float32) if pieces else np.zeros(1, dtype=np.float32)
    return audio_concat, sample_rate

