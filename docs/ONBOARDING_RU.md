## YouTubeStory — установка и запуск

Короткий гид, чтобы вы быстро поставили окружение и начали генерировать видео без погружения в код.

### Самый быстрый старт (1 клик)
1) Дважды кликни `start.cmd` в корне проекта. Он:
   - поставит FFmpeg, ImageMagick, Ollama (через winget),
   - настроит `IMAGEMAGICK_BINARY`,
   - использует готовый `myenv` или создаст `.venv` и поставит зависимости,
   - скачает модели XTTS v2 и Whisper small,
   - подтянет `ollama pull llama3.2:3b`.
2) После этого сразу проверь короткий рендер:
```bash
myenv\Scripts\python.exe scripts\pipeline_cli.py --test
```
Если `myenv` нет, используй `.venv`:
```bash
.venv\Scripts\python.exe scripts\pipeline_cli.py --test
```

### Старт (пошагово)
0) Клонируем репозиторий с github:
```bash
git clone https://github.com/VaynZXC/youtube_automation.git
```
1) Установи 3 вещи (просто жми Next/Install):
   - FFmpeg (Windows build) → [скачать](https://www.gyan.dev/ffmpeg/builds/)
   - ImageMagick (Windows) → [скачать](https://imagemagick.org/script/download.php#windows)
   - Ollama → [скачать](https://ollama.com/)

2) Ничего из Python ставить не нужно — в архиве уже есть папка `myenv` (готовая среда).

3) Открой папку проекта, запусти PowerShell в ней:
   - В проводнике нажми в адресной строке и напиши: `powershell`, Enter

4) Подготовь Ollama (локальная нейросеть для текста):
   - Открой Ollama (после установки найди в пуске)
   - В PowerShell выполни:
```bash
ollama pull llama3.2:3b
```

5) Подготовь ассеты (без них видео не соберётся):
   - Голос (референс): положи файл в `assets/audio/voices/` и назови так, чтобы в начале было `male_...` или `female_...` (например: `female_anna.wav`, `male4.wav`, `female_4124124.mp4`). Длинна ~1 минута.
   - Видео фон: просто скачай готовые по списку:
```bash
myenv\Scripts\python.exe scripts\download_from_yt.py scripts\bg_list.txt
```
   - Эффекты: скачай «video overlay black background mp4» с любого сайта, положи `.mp4` в `assets/effects/`. Обязательно выбирай эффекты на чёрном фоне иначе будет плохо работать.
   - Шрифты: скачай `.ttf/.otf` с Google Fonts и положи в `assets/fonts/`.

6) Как сделать по одному видео на каждый канал?
   Открой файл `channels/channels.txt` и впиши там названия каналов (по одному на строку). Пример:
```
ToriStory
ThreadVault
MidnightConfessionals
RealTalkChronicles
AITA Archives
```

9) Запусти создание сценариев:
```bash
myenv\Scripts\python.exe queue_story_producer.py
```
    По дефолту у тебя их будет создаваться 10 штук. Но ты можешь создавать и по одному дописав в еонце --count 1:
```bash
myenv\Scripts\python.exe queue_story_producer.py --count 1
```
    Когда создание сценария закончится у тебя появится папка projectN в папук final
    (Это папка в которой будут появляться все твои видео).
    Далее мы запускаем создание озвучки под этоту историю:
```bash
myenv\Scripts\python.exe queue_tts_worker.py
```
    У нас появится файл story.wav. Это наша озвучка которая теперь будет использоваться во всех видео в этом проекте.
    Это сделано что бы уменьшить затрату времени на создание отдельной озвучки под каждый видео. Если хочешь что бы в
    кажлом видео была уникальная озвучка, просто создавай на каждый канал по одному проекту.
    Когда у нас уже есть готовый сценарий и озвучка, вы запускаем создание видео в этом проекте.
```bash
myenv\Scripts\python.exe queue_render_worker.py
```
    Для тестов можешь использовать приписку max_duration 30, это значит что видео будут создаваться не длинее чем 30 секунд.
```bash
myenv\Scripts\python.exe queue_render_worker.py max_duration 30
```
    В проекте будет создаваться ровно столько видео, сколко у тебя каналов в файле channels/channels.txt. Для каждого видео создаётся уникальное интро с оглошением канала в начале, так что будь внимателен с установкой названий в файле. 
Видео лежат в `final/project.../v01`, `v02`, …




<------------------------------------------------------------------------->
|    Дальше более сложная инфа и если что то не работает или обращайся    |
|           ко мне или если проект запущен в cursor - то просто           |
|        спрашивай любые вопросы по проекту и ошибкам в чате справа.      |
<------------------------------------------------------------------------->



### Структура
- **LLM (Ollama)**: пишет историю по теме
- **TTS (XTTS v2)**: озвучивает голосом из референс-аудио
- **Whisper**: получает тайминги слов для анимированных субтитров
- **FFmpeg/MoviePy**: собирает финальное видео 1280×720 с бэкграундом и эффектом

---

## TL;DR (Windows, PowerShell)
1) Установите Python 3.11, FFmpeg (с NVENC), ImageMagick, Ollama (см. ниже Требования)
2) Активируйте виртуальное окружение и поставьте зависимости:
```bash
py -3.11 -m venv .venv
./.venv/Scripts/Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
pip install moviepy numpy soundfile requests TTS openai-whisper
```
3) Скачайте модель LLM в Ollama:  (тут понадобиться ещё в браузере скачать модель ollama с официального сайта)
```bash
ollama pull llama3.2:3b
```
4) Подготовьте ассеты: положите любой голос в `assets/audio/voices/` (например, `female.wav`), проверьте что есть папки с видео в `assets/videos/` и эффект в `assets/effects/`.
5) Быстрая проверка (короткий ролик):
```bash
python scripts/pipeline_cli.py --test
```
Финал: смотрите папку `final/project.../` — там будут `story.txt`, `story.wav`, `video.mp4`.

---

## Требования
- **Windows 10/11**, PowerShell
- **Python 3.11**
- **NVIDIA GPU** с драйвером и **CUDA 12.1**, NVENC для ускоренного кодирования
- **FFmpeg** со встроенным NVENC (проверьте `h264_nvenc`):
```bash
ffmpeg -hide_banner -encoders | findstr /I nvenc
```
- **ImageMagick** (нужен `convert.exe`). Рекомендуется портативная сборка; по умолчанию проект ждёт путь:
`C:\Program Files\ImageMagick-6.9.13-26-portable-Q16-x64\convert.exe`
- **Ollama** (локальный LLM): запущенный сервис на `http://localhost:11434`

Полезные ссылки: 
[FFmpeg builds](https://www.gyan.dev/ffmpeg/builds/), 
[ImageMagick downloads](https://imagemagick.org/script/download.php#windows), 
[Ollama](https://ollama.com/).

---

## Установка (пошагово)
1) Клонируйте или скопируйте проект в удобную папку
2) Создайте и активируйте venv (один раз на машину):
```bash
py -3.11 -m venv .venv
./.venv/Scripts/Activate.ps1
```
3) Установите зависимости (база + дополнительные, см. `docs/DEPENDENCIES.md`):
```bash
python -m pip install -U pip
pip install -r requirements.txt
pip install moviepy numpy soundfile requests TTS openai-whisper
```
4) Поставьте FFmpeg и добавьте `bin` в PATH. Проверьте NVENC (команда выше)
5) Поставьте ImageMagick. Если путь `convert.exe` отличается — обновите путь в проекте (см. раздел Настройки ниже)
6) Поставьте Ollama и скачайте модели:
```bash
ollama pull llama3.2:3b
```
(Опционально) для альтернатив: `ollama pull llama3.1:8b`

---

## Настройки ассетов
- **Голос (референс)**: положите файл в `assets/audio/voices/` (поддержка wav/mp3/flac/m4a/ogg). Пример: `assets/audio/voices/female.wav` Название файла обязательно должно содержать или male или female в начале.
- **Фоновые видео**: папки внутри `assets/videos/` (MP4/MOV/AVI), например: `assets/videos/walking`
- **Оверлей-эффект**: файл в `assets/effects/` (MP4). Важно: эффекты должны быть на чёрном фоне (black background), чтобы корректно смешиваться поверх фона. Можно настроить диапазон прозрачности для конкретного файла в `assets/effects/attribution.txt`, строкой вида: `vintage7.mp4 | 20-50` (проценты).
- **Шрифт субтитров**: в `assets/fonts/` уже есть готовые (`Impact.ttf` и др.). Дополняйте `.ttf/.otf` со шрифтов (например, Google Fonts).

---

## Загрузка ассетов (видео/эффекты/шрифты)
- **Видео с YouTube** (в `assets/videos/walking/<N>/video.mp4`):
```bash
python scripts/download_from_yt.py https://www.youtube.com/watch?v=XXXXXXXXXXX
```
или пакетно по списку ссылок (см. `scripts/bg_list.txt`):
```bash
python scripts/download_from_yt.py scripts/bg_list.txt
```
Скрипт спросит качество/обрезку. Файлы раскладываются по пронумерованным подпапкам.

- **Эффекты**: скачивайте любые «video overlays» c чёрным фоном (black background), форматы MP4/MOV/AVI. Сложите в `assets/effects/`. При желании задайте диапазон прозрачности в `assets/effects/attribution.txt`:
```
my_overlay.mp4 | 15-40
```

- **Шрифты**: скачайте `.ttf/.otf` (например, Google Fonts) и положите в `assets/fonts/`.

---

## Как устроен проект (3 этапа)
- **1) Сценарий (Story)**: создаётся папка проекта `final/projectN/` и файл `story.txt`.
  - Один проект через интерактив: `python make_full_video.py --test` (быстро) или без `--test` (полная длина)
  - Массовая подготовка проектов (только текст):
    ```bash
    python queue_story_producer.py --topic "Your topic" --target_words 3800 --count 5
    ```

- **2) Озвучка (TTS)**: на основе `story.txt` получается `story.wav` с клонированным голосом.
  - По очереди для всех проектов: `python queue_tts_worker.py --device cuda`

- **3) Рендер (Video)**: сборка финального видео с субтитрами/фоном/эффектами.
  - Один ролик целиком (без очереди): `python scripts/pipeline_cli.py`
  - Очередью и по каналам (см. ниже): `python queue_render_worker.py`

---

## Рендер по каналам (one video per channel)
- Укажите каналы в `channels/channels.txt` (по одному на строку). Пример:
```
ToriStory
ThreadVault
MidnightConfessionals
RealTalkChronicles
AITA Archives
```
- Для каждого названия желателен каталог `channels/<ИмяКанала>/` с файлами:
  - `description.txt` — базовое описание канала
  - `tags.txt` — базовые теги (через запятую)
- Запустите рендер-воркер:
```bash
python queue_render_worker.py
```
Он пройдётся по всем проектам в `final/` с готовым `story.wav` и создаст по одному видео на каждый канал, в подпапках `v01`, `v02`, … внутри проекта. Если ассетов не хватает для полной уникальности, воркер уменьшит число вариантов.

## Запуск
### Вариант А — быстрый тест (короткий ролик)
```bash
python scripts/pipeline_cli.py --test
```
Используются значения по умолчанию: тема, шрифт, эффект, первый доступный голос, короткая длительность.

### Вариант B — интерактивный полный рендер
```bash
python make_full_video.py
```
Скрипт задаст вопросы (тема, голос, папка с видео, эффект, шрифт). Для авто-режима можно добавить флаг `--test` или переменную `YTSTORY_NONINTERACTIVE=1`.

### Вариант C — через CLI с параметрами
```bash
python scripts/pipeline_cli.py \
  --topic "A life-changing secret revealed after years" \
  --voice assets/audio/voices/female.wav \
  --background assets/videos/walking \
  --effect assets/effects/vintage.mp4 \
  --font assets/fonts/Impact.ttf \
  --mode animated
```
Выход: папка `final/projectN/` с `story.txt`, `story.wav`, `video.mp4`.

---

## Настройки и переменные окружения
- Если ImageMagick установлен в другой путь — обновите путь к `convert.exe` в файле сборки видео (см. строку с `change_settings({"IMAGEMAGICK_BINARY": ...})`).
- `LEONARDO_API_KEY` — опционально: если задать, после рендера будет сгенерирована миниатюра (thumbnail) через Leonardo AI.
- `OLLAMA_URL` — если Ollama слушает не на `http://localhost:11434`.
- `YTSTORY_NONINTERACTIVE=1` — не задавать вопросы в `make_full_video.py`.

---

## Проверка окружения
```bash
python -V
ffmpeg -hide_banner -encoders | findstr /I nvenc
ollama --version
```

---

## Частые проблемы и решения
- «ffmpeg не найден» — установите FFmpeg и добавьте его `bin` в PATH, перезапустите PowerShell
- «NVENC не работает» — сборка FFmpeg без NVENC; используйте сборку с NVENC или проект авто-откатится на CPU (x264)
- «ImageMagick не найден» — проверьте путь к `convert.exe` в настройках проекта
- «TTS (XTTS v2) не загружается» — обновите зависимости:
```bash
pip install -U TTS transformers torch torchaudio
```
или используйте проверенные версии (см. сообщения в консоли `make_full_video.py`)
- «Ollama не отвечает» — запустите Ollama Desktop/Service или проверьте `OLLAMA_URL`

---

## Где искать результаты
Все сгенерированные материалы складываются в `final/project.../`:
- `story.txt` — текст истории
- `story.wav` — озвучка
- `video.mp4` — финальное видео 1280×720

Готово! Если появятся вопросы, смотрите также `docs/DEPENDENCIES.md`.


