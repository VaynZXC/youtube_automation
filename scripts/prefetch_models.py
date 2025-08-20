import argparse
import os


def prefetch_tts():
    # Coqui TTS: tts_models/multilingual/multi-dataset/xtts_v2
    from TTS.api import TTS  # type: ignore

    model_id = "tts_models/multilingual/multi-dataset/xtts_v2"
    # Достаточно инициализации — веса будут загружены
    _ = TTS(model_id)


def prefetch_whisper():
    import whisper  # type: ignore

    model = whisper.load_model("small")
    # Пробный вызов encoder, чтобы гарантированно скачать веса
    _ = getattr(model, "dims", None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tts", action="store_true")
    ap.add_argument("--whisper", action="store_true")
    args = ap.parse_args()

    # Направляем кэши в локальную папку проекта (если не настроены)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    cache_dir = os.path.join(repo_root, ".cache")
    os.makedirs(cache_dir, exist_ok=True)
    os.environ.setdefault("HF_HOME", cache_dir)
    os.environ.setdefault("XDG_CACHE_HOME", cache_dir)

    if args.tts:
        prefetch_tts()
    if args.whisper:
        prefetch_whisper()


if __name__ == "__main__":
    main()


