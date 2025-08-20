import os
import numpy as np


def main() -> int:
    # Ensure local caches
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    cache_dir = os.path.join(repo_root, ".cache")
    os.makedirs(cache_dir, exist_ok=True)
    os.environ.setdefault("HF_HOME", cache_dir)
    os.environ.setdefault("XDG_CACHE_HOME", cache_dir)
    print(f"HF_HOME={os.environ.get('HF_HOME')}")
    print(f"XDG_CACHE_HOME={os.environ.get('XDG_CACHE_HOME')}")

    # Safety patch for PyTorch 2.6+ weights_only default
    try:
        import torch  # type: ignore
        try:
            from torch.serialization import add_safe_globals  # type: ignore
            # Allowlist XTTS config classes used in checkpoints
            from TTS.tts.configs.xtts_config import XttsConfig  # type: ignore
            from TTS.tts.models.xtts import XttsAudioConfig  # type: ignore
            try:
                add_safe_globals([XttsConfig, XttsAudioConfig])
            except Exception:
                pass
        except Exception:
            pass
        # Fallback: force weights_only=False
        try:
            _orig = torch.load
            def _patched(*args, **kwargs):
                if "weights_only" not in kwargs:
                    kwargs["weights_only"] = False
                return _orig(*args, **kwargs)
            torch.load = _patched  # type: ignore
        except Exception:
            pass
    except Exception:
        pass

    # Load XTTS v2
    from TTS.api import TTS  # type: ignore

    model_id = "tts_models/multilingual/multi-dataset/xtts_v2"
    print(f"Loading model: {model_id} …")
    tts = TTS(model_id)
    # Prefer reference voice file from assets/audio/voices (female*/male*)
    voice_wav = None
    try:
        voices_dir = os.path.join(repo_root, "assets", "audio", "voices")
        cand = []
        for name in sorted(os.listdir(voices_dir)):
            low = name.lower()
            if (low.startswith("female") or low.startswith("male")) and low.endswith((".wav",".mp3",".flac",".m4a",".ogg")):
                cand.append(os.path.join(voices_dir, name))
        if cand:
            voice_wav = cand[0]
    except Exception:
        voice_wav = None
    # List preset speakers if available
    speakers = getattr(tts, "speakers", None)
    if speakers:
        print("Speakers (first 10):", list(speakers)[:10])
    # Generate test with preset (no reference)
    text = "This is a short test. The voice should be audible."
    if voice_wav:
        print(f"Synth with reference: {voice_wav} …")
        wav = tts.tts(text=text, language="en", speaker_wav=voice_wav)
    else:
        print("Synth without reference …")
        wav = tts.tts(text=text, language="en")
    arr = np.asarray(wav, dtype=np.float32).flatten()
    amp = float(np.max(np.abs(arr))) if arr.size else 0.0
    print(f"len={arr.size}, amp={amp:.6f}")
    out = os.path.join(repo_root, "_tts_smoke.wav")
    try:
        import soundfile as sf  # type: ignore
        sf.write(out, arr, 24000, subtype="PCM_16")
        print("Wrote:", out)
    except Exception as e:
        print("Failed to write wav:", e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


