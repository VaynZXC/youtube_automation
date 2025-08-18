# download_bg.py  – скачивает ролик фоном + ведёт атрибуцию

import sys, re, os, pathlib, textwrap, subprocess, shutil, yt_dlp

BG_DIR       = pathlib.Path("assets") / "videos" / "walking"
BG_DIR.mkdir(exist_ok=True)
ATTR_FILE    = BG_DIR / "attribution.txt"
DONE_MARK    = " # скачано"
NO_LIC_MARK  = " # нет лицензии"

# ---------- вспомогалки ---------------------------------------------------
def next_index() -> int:
    """Returns next numeric subfolder index inside BG_DIR (1,2,3,...)."""
    nums = []
    for p in BG_DIR.iterdir():
        if p.is_dir():
            m = re.fullmatch(r"(\d+)", p.name)
            if m:
                nums.append(int(m.group(1)))
    return (max(nums) + 1) if nums else 1

def human_size(b: int) -> str:
    for unit in ('B','KB','MB','GB'):
        if b < 1024: return f"{b:.0f}{unit}"
        b /= 1024
    return f"{b:.1f}TB"

def print_info(info: dict) -> None:
    print("\n" + "-"*65)
    print(f"Название  : {info.get('title','?')}")
    print(f"Канал     : {info.get('uploader','?')}")
    license_yt = info.get('license') or 'unknown'
    print(f"Лицензия  : {license_yt}")
    dur = info.get('duration')
    if dur:
        mm, ss = divmod(int(dur), 60)
        print(f"Длина     : {mm}:{ss:02d}")
    # Первый доступный формат – просто для справки
    f0 = (info.get('formats') or [{}])[-1]
    if f0:
        print(f"Качество  : {f0.get('format_note','?')}  "
              f"{f0.get('height','?')}p  {human_size(f0.get('filesize',0))}")
    print("-"*65)


def collect_available_heights(info: dict) -> list[int]:
    heights = set()
    for f in info.get('formats') or []:
        if f.get('vcodec') and f.get('vcodec') != 'none':
            h = f.get('height')
            if isinstance(h, int) and h > 0:
                heights.add(h)
    return sorted(heights, reverse=True)


def prompt_quality(heights: list[int]) -> int | None:
    if not heights:
        return None
    print("Доступные качества:")
    shown = []
    for i, h in enumerate(heights, 1):
        label = f"{h}p"
        print(f"  {i}. {label}")
        shown.append(h)
    ans = input("Выберите номер качества (Enter = лучшее): ").strip()
    if not ans:
        return None
    try:
        ix = int(ans)
        if 1 <= ix <= len(shown):
            return shown[ix - 1]
    except ValueError:
        pass
    print("Некорректный выбор, будет скачано лучшее доступное качество.")
    return None


def prompt_trim_seconds() -> int:
    cut = input("Обрезать начало? [y/N] ").strip().lower()
    if cut != 'y':
        return 0
    while True:
        val = input("Сколько секунд от начала обрезать? (целое число): ").strip()
        try:
            sec = int(val)
            if sec >= 0:
                return sec
        except ValueError:
            pass
        print("Введите неотрицательное целое число.")


def ffmpeg_trim_start(in_path: pathlib.Path, seconds: int) -> pathlib.Path | None:
    if seconds <= 0:
        return None
    if not shutil.which('ffmpeg'):
        print("⚠ ffmpeg не найден в PATH — пропускаю обрезку.")
        return None
    tmp_out = in_path.with_suffix("")
    tmp_out = tmp_out.with_name(in_path.stem + f"_cut{seconds}s").with_suffix(".mp4")
    cmd = [
        'ffmpeg', '-y',
        '-ss', str(seconds),
        '-i', str(in_path),
        '-c', 'copy',
        '-movflags', '+faststart',
        str(tmp_out),
    ]
    print(f"\n>>> Обрезаю первые {seconds} c: {' '.join(cmd)}\n")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        print("✖ ffmpeg не смог обрезать (возможно, нет ключевого кадра), оставляю оригинал.")
        return None
    try:
        os.replace(tmp_out, in_path)
        print("✓ Файл обрезан и заменён.")
    except Exception:
        print(f"✓ Создан обрезанный файл: {tmp_out.name}")
        return tmp_out
    return in_path


def ffprobe_duration_seconds(path: pathlib.Path) -> float | None:
    if not shutil.which('ffprobe'):
        return None
    cmd = [
        'ffprobe', '-v', 'error', '-show_entries', 'format=duration',
        '-of', 'default=nokey=1:noprint_wrappers=1', str(path)
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT)
        return float(out.decode().strip())
    except Exception:
        return None


def _format_hms(seconds: float) -> str:
    s = max(0, int(seconds))
    hh = s // 3600
    mm = (s % 3600) // 60
    ss = s % 60
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def ffprobe_has_audio_stream(path: pathlib.Path) -> bool | None:
    """Return True if file has at least one audio stream (None if ffprobe unavailable)."""
    if not shutil.which('ffprobe'):
        return None
    cmd = [
        'ffprobe', '-v', 'error',
        '-select_streams', 'a:0',
        '-show_entries', 'stream=codec_name',
        '-of', 'default=nokey=1:noprint_wrappers=1', str(path)
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT)
        return bool(out.decode().strip())
    except Exception:
        return False


def split_video_equal_parts(in_path: pathlib.Path, parts: int, base_index: int, title: str, author: str, link: str) -> None:
    if parts <= 1:
        return
    if not shutil.which('ffmpeg'):
        print("⚠ ffmpeg не найден в PATH — пропускаю разбиение на части.")
        return
    dur = ffprobe_duration_seconds(in_path)
    if not dur or dur <= 1:
        print("⚠ Не удалось определить длительность — пропускаю разбиение на части.")
        return
    seg = dur / parts
    # Удалим исходный файл после успешного разбиения
    for i in range(parts):
        start = i * seg
        # последняя часть до конца
        args = ['ffmpeg', '-y', '-ss', _format_hms(start), '-i', str(in_path)]
        if i < parts - 1:
            args += ['-t', _format_hms(seg)]
        args += ['-c', 'copy', '-movflags', '+faststart']
        part_dir = BG_DIR / f"{base_index}_{i+1}"
        part_dir.mkdir(parents=True, exist_ok=True)
        out_file = part_dir / 'video.mp4'
        args += [str(out_file)]
        print(f">>> Режу часть {i+1}/{parts} …")
        proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            print(f"✖ Не удалось создать часть {i+1}/{parts}")
            continue
        # атрибуция для части
        line = f'{base_index}_{i+1} — "{title}" – {author} ({link}) {i+1}/{parts}\n'
        with ATTR_FILE.open("a", encoding="utf‑8") as f:
            f.write(line)
    try:
        in_path.unlink(missing_ok=True)
    except Exception:
        pass

# ---------- загрузка ------------------------------------------------------
def download_with_prompt(
    url: str,
    height_override: int | None = None,
    cut_override_sec: int | None = None,
    parts_override: int | None = None,
    interactive: bool = True,
) -> None:
    ydl_opts_info = {"skip_download": True, "quiet": True}
    with yt_dlp.YoutubeDL(ydl_opts_info) as ydl:
        info = ydl.extract_info(url, download=False)

    print_info(info)

    idx       = next_index()
    target_dir = BG_DIR / str(idx)
    target_dir.mkdir(parents=True, exist_ok=True)
    outname   = "video.mp4"

    # Качество
    heights = collect_available_heights(info)
    chosen_h = height_override if height_override else (prompt_quality(heights) if interactive else None)
    has_ffmpeg = shutil.which('ffmpeg') is not None
    if chosen_h:
        if has_ffmpeg:
            fmt = (
                f"bestvideo[height<=?{chosen_h}]+bestaudio/"
                f"best[height<=?{chosen_h}][acodec!=none][vcodec!=none]/"
                f"best[ext=mp4][height<=?{chosen_h}][acodec!=none][vcodec!=none]"
            )
        else:
            fmt = (
                f"best[height<=?{chosen_h}][acodec!=none][vcodec!=none]/"
                f"best[ext=mp4][height<=?{chosen_h}][acodec!=none][vcodec!=none]"
            )
    else:
        if has_ffmpeg:
            fmt = (
                "bestvideo+bestaudio/"
                "best[acodec!=none][vcodec!=none]/"
                "best[ext=mp4][acodec!=none][vcodec!=none]"
            )
        else:
            fmt = (
                "best[acodec!=none][vcodec!=none]/"
                "best[ext=mp4][acodec!=none][vcodec!=none]"
            )

    # Шаблон имени файла и опции с учётом наличия ffmpeg
    if has_ffmpeg:
        outtmpl = str(target_dir / outname)
        ydl_opts_dl = {
            "format": fmt,
            "merge_output_format": "mp4",
            "outtmpl": outtmpl,
            "quiet": False,
        }
    else:
        outtmpl = str(target_dir / "video.%(ext)s")
        ydl_opts_dl = {
            "format": fmt,
            "outtmpl": outtmpl,
            "quiet": False,
        }

    print("\n>>> Скачиваем…\n")
    with yt_dlp.YoutubeDL(ydl_opts_dl) as ydl:
        ydl.download([url])

    # Определяем итоговый файл
    if has_ffmpeg:
        out_path = target_dir / outname
    else:
        # ищем файл вида video.* (кроме .part)
        candidates = [p for p in target_dir.iterdir() if p.is_file() and p.name.startswith("video.") and not p.name.endswith('.part')]
        out_path = candidates[0] if candidates else (target_dir / "video.mp4")

    # Проверяем наличие аудиопотока; если нет — повторяем загрузку прогрессивного формата с аудио
    has_audio = ffprobe_has_audio_stream(out_path)
    if has_audio is False:
        print("\n⚠ Похоже, файл без звука. Пробую прогрессивный формат с аудио…\n")
        try:
            # удалим предыдущий файл, чтобы не мешал
            try:
                out_path.unlink(missing_ok=True)
            except Exception:
                pass
            fallback_fmt = (
                (f"best[height<=?{chosen_h}][ext=mp4][acodec!=none][vcodec!=none]/"
                 f"best[height<=?{chosen_h}][acodec!=none][vcodec!=none]")
                if chosen_h else
                "best[ext=mp4][acodec!=none][vcodec!=none]/best[acodec!=none][vcodec!=none]"
            )
            fallback_opts = {
                "format": fallback_fmt,
                "outtmpl": str(target_dir / "video.%(ext)s"),
                "quiet": False,
            }
            with yt_dlp.YoutubeDL(fallback_opts) as ydl:
                ydl.download([url])
            # переопределим out_path
            candidates2 = [p for p in target_dir.iterdir() if p.is_file() and p.name.startswith("video.") and not p.name.endswith('.part')]
            if candidates2:
                out_path = candidates2[0]
        except yt_dlp.utils.DownloadError as e:
            print(f"✖ Не удалось перекачать прогрессивный вариант: {e}")

    # ---------- атрибуция --------------
    title  = info.get("title", "Unknown title").replace('\n',' ')
    author = info.get("uploader", "Unknown author")
    link   = f"https://youtube.com/watch?v={info['id']}"
    line   = f'{idx} — "{title}" – {author} ({link})\n'

    with ATTR_FILE.open("a", encoding="utf‑8") as f:
        f.write(line)

    # Обрезка начала по желанию
    cut_sec = cut_override_sec if cut_override_sec is not None else (prompt_trim_seconds() if interactive else 0)
    if cut_sec and cut_sec > 0:
        ffmpeg_trim_start(out_path, cut_sec)

    # Разбиение на части (если задано)
    parts = parts_override if parts_override is not None else 1
    if parts and parts > 1:
        split_video_equal_parts(out_path, parts, idx, title, author, link)
    else:
        print(f"\n✔ Скачано в {target_dir.name}\\{out_path.name}")
        print(f"✓ Запись добавлена в {ATTR_FILE.name}")

# ---------- entry point ---------------------------------------------------
def parse_list_file(path: pathlib.Path) -> list[tuple[int, str, int | None, int | None, int | None]]:
    """Parse list file. Returns (line_index, url, height_p, cut_seconds, parts)."""
    entries: list[tuple[int, str, int | None, int | None, int | None]] = []
    text = path.read_text(encoding="utf-8")
    for i, raw in enumerate(text.splitlines()):
        stripped = raw.strip()
        if not stripped or stripped.startswith('#'):
            continue
        # remove trailing inline comment part ' # ...'
        line = stripped
        if ' #' in line:
            line = line.split(' #', 1)[0].strip()
        url = line
        cut_sec: int | None = None
        height: int | None = None
        parts_num: int | None = None
        tokens = line.split()
        if tokens:
            url = tokens[0]
        # accept up to three following tokens: height (720p/720), cut (cut=NN or NN/s), parts integer
        for token in tokens[1:4]:
            if not token:
                continue
            m = re.fullmatch(r"cut\s*=\s*(\d+)", token, flags=re.IGNORECASE)
            if m:
                cut_sec = int(m.group(1))
                continue
            # 20s suffix or plain integer for cut
            ms = re.fullmatch(r"(\d+)s", token, flags=re.IGNORECASE)
            if ms and cut_sec is None:
                cut_sec = int(ms.group(1))
                continue
            try:
                v = int(token)
                if height is None and v >= 100:
                    height = v
                    continue
                if cut_sec is None and v >= 0:
                    cut_sec = v
                    continue
            except ValueError:
                pass
            # 720p or 1080p
            mh = re.fullmatch(r"(\d{3,4})p", token, flags=re.IGNORECASE)
            if mh:
                height = int(mh.group(1))
                continue
            # parts integer (x4 or plain >1 and <100)
            mp = re.fullmatch(r"x(\d+)", token, flags=re.IGNORECASE)
            if mp:
                parts_num = max(2, int(mp.group(1)))
                continue
            try:
                vv = int(token)
                if vv > 1 and vv < 100 and parts_num is None:
                    parts_num = vv
            except ValueError:
                pass
        entries.append((i, url, height, cut_sec, parts_num))
    return entries


def is_cc_by_license(license_text: str | None) -> bool:
    if not license_text:
        return False
    s = license_text.lower()
    return ("creative" in s and "commons" in s) and ("attribution" in s or s.startswith("cc by") or "cc-by" in s)


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else input("Вставьте URL или путь к файлу со списком URL: ").strip()
    if not src:
        sys.exit("Источник не указан.")
    try:
        def _resolve_source(s: str) -> tuple[pathlib.Path | None, str | None]:
            # Treat as URL if starts with http(s) or ytsearch:
            if re.match(r"^(https?://|ytsearch:)", s, flags=re.IGNORECASE):
                return None, s
            # Try current cwd, scripts dir, project root
            candidates = [
                pathlib.Path(s),
                pathlib.Path(__file__).resolve().parent / s,
                pathlib.Path(__file__).resolve().parent.parent / s,
            ]
            for c in candidates:
                if c.exists() and c.is_file():
                    return c, None
            return None, None

        p, resolved_url = _resolve_source(src)
        if p is not None:
            items = parse_list_file(p)
            if not items:
                sys.exit("Список пуст.")
            # Пройдём по списку: если нет CC BY — помечаем в файле, но тоже скачиваем
            lines = p.read_text(encoding="utf-8").splitlines()
            updated = False
            for idx, url, h, cut, parts in items:
                # Пропускаем, если уже помечено как скачано
                if DONE_MARK in lines[idx]:
                    print(f"Пропуск (уже скачано): {url}")
                    continue
                try:
                    with yt_dlp.YoutubeDL({"skip_download": True, "quiet": True}) as ydl:
                        info = ydl.extract_info(url, download=False)
                    lic = info.get("license")
                    if not is_cc_by_license(lic):
                        if NO_LIC_MARK not in lines[idx]:
                            lines[idx] = lines[idx] + NO_LIC_MARK
                            updated = True
                        print(f"Нет CC BY: {url} — помечаю и скачиваю")
                    download_with_prompt(url, height_override=h, cut_override_sec=cut, parts_override=parts, interactive=False)
                    # пометка как скачано
                    if DONE_MARK not in lines[idx]:
                        lines[idx] = lines[idx] + DONE_MARK
                        updated = True
                except yt_dlp.utils.DownloadError as e:
                    print(f"✖ yt-dlp error для {url}: {e}")
            if updated:
                p.write_text("\n".join(lines), encoding="utf-8")
        elif resolved_url is not None:
            download_with_prompt(resolved_url, interactive=True)
        else:
            sys.exit("Не удалось найти файл списка. Укажи абсолютный путь или положи файл рядом со скриптом/в корне проекта.")
    except yt_dlp.utils.DownloadError as e:
        sys.exit(f"✖ yt‑dlp error: {e}")
