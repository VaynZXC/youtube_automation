# Зависимости и модели (нейросети)

Краткий справочник по тому, что используется для генерации видео в проекте.

## Системные требования

- **Python**: 3.11 (рекомендуется)
- **GPU/Драйверы**: NVIDIA GPU с поддержкой CUDA 12.1 и NVENC (для PyTorch + ускоренного рендера)
- **FFmpeg**: сборка с NVENC и фильтрами CUDA/ASS (`h264_nvenc`, `scale_cuda`, `hwupload_cuda`, `subtitles`)
- **ImageMagick**: бинарь `convert.exe` (в коде ожидается путь `C:\Program Files\ImageMagick-6.9.13-26-portable-Q16-x64\convert.exe` — при необходимости обновите в `make_full_video.py`)
- **Ollama**: локальный сервер LLM на `http://localhost:11434` (переменная `OLLAMA_URL` опциональна)

## Python-зависимости (pip)

Установка базовых зависимостей:

```bash
pip install -r requirements.txt
```

Текущий `requirements.txt` (ключевое):

- PyTorch (+ CUDA 12.1, Windows): `torch==2.3.1+cu121`, `torchaudio==2.3.1+cu121`, `torchvision==0.18.1+cu121`
- Генеративные модели: `diffusers>=0.30.0`, `transformers>=4.44.2`, `accelerate>=1.10.0`, `safetensors>=0.4.5`, `einops>=0.8.0`, `xformers==0.0.27.post2`
- Вспомогательные: `invisible-watermark>=0.2.0`, `Pillow>=10.4.0`, `opencv-python>=4.10.0.84`, `sentencepiece>=0.2.0`, `peft>=0.11.1`

Явно используемые в коде (если чего-то нет в `requirements.txt`, установите дополнительно):

- **Обработка аудио/видео и утилиты**: `moviepy`, `numpy`, `soundfile`, `requests`
- **TTS (озвучка)**: `TTS` (Coqui TTS)
- **Whisper**: `openai-whisper` (импортируется как `whisper`)

Пример доустановки недостающих пакетов:

```bash
pip install moviepy numpy soundfile requests TTS openai-whisper
```

Кеши HuggingFace перенаправляются в `.cache/` проекта: переменные `HF_HOME`, `TRANSFORMERS_CACHE` выставляются в некоторых скриптах автоматически.

## Используемые модели (нейросети)

### Ядро пайплайна видео

- **LLM (сюжет)**: Ollama локально
  - По умолчанию: `llama3.2:3b`
  - Опционально: `llama3.1:8b`
  - Подготовка моделей:
    ```bash
    ollama pull llama3.2:3b
    ollama pull llama3.1:8b
    ```

- **TTS (озвучка)**: Coqui TTS
  - Модель: `tts_models/multilingual/multi-dataset/xtts_v2`
  - Скачивается автоматически при первом запуске TTS

- **Субтитры (ASR)**: OpenAI Whisper
  - Размеры: `small` (по умолчанию для анализа слов), местами `tiny`
  - Загружается автоматически при первом вызове

- **Композиция видео**: FFmpeg с NVENC + фильтры CUDA/ASS; MoviePy для сборки базового клипа

### Генерация изображений (опционально)

- **Stable Diffusion v1.5** (через diffusers)
  - Checkpoint: `runwayml/stable-diffusion-v1-5`
  - Используется в `scripts/sd_image_gen.py` для генерации сцен/миниатюр

- **LoRA (обучение, опционально)** для SDXL
  - Базовая модель: `stabilityai/stable-diffusion-xl-base-1.0`
  - Генерация команды обучения: `scripts/train_lora_sdxl.py`

- **EdenAI API** (альтернативные провайдеры изображений, опционально)
  - Скрипт: `scripts/generate_image_edenai.py` (нужен API-ключ)

## Замечания по производительности

- На GPU используется `torch.float16`, `xformers` и NVENC (`h264_nvenc`) для ускорения рендера.
- При отсутствии GPU все части работают на CPU, но существенно медленнее (особенно TTS и SD).

## Быстрая проверка окружения

```bash
python -V
ffmpeg -hide_banner -encoders | findstr /I nvenc
ollama --version
```


