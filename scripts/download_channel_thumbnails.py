import os
import re
import sys
import time
import json
from pathlib import Path
from typing import List, Optional, Tuple

import yt_dlp  # type: ignore
import requests


def _now_ms() -> int:
    return int(time.time() * 1000)


def _format_ms(ms: int) -> str:
    sec = ms / 1000.0
    return f"{sec:.2f}s"


def sanitize_dir_name(name: str) -> str:
    t = name.strip()
    # Заменим недопустимые в именах каталогов символы на '_'
    t = re.sub(r"[\\/:*?\"<>|]+", "_", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t or "channel"


def derive_popular_tab_url(channel_url: str) -> str:
    url = channel_url.strip()
    if not re.match(r"^https?://", url, flags=re.IGNORECASE):
        raise SystemExit("Ожидался URL, начинающийся с http(s)://")
    # Уберём хвостовые параметры и якоря, сохраним базу
    base, *_ = url.split("?", 1)
    base = base.rstrip("/")
    # Если конкретное видео/shorts — это не канал
    if re.search(r"/watch|/shorts|/clip/", base):
        raise SystemExit("Нужен URL канала (например, https://www.youtube.com/@handle)")
    if not re.search(r"/(videos|featured|streams|shorts)$", base):
        base = base + "/videos"
    # Параметры сортировки по популярности для каналов
    # Исторически: view=0&sort=p&flow=grid. yt-dlp корректно понимает этот таб.
    return base + "?view=0&sort=p&flow=grid"


def probe_channel_name(popular_url: str) -> str:
    opts = {
        "quiet": True,
        "skip_download": True,
        "extract_flat": True,
        "playlistend": 1,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(popular_url, download=False)
        # Пытаемся вытащить имя канала с разных мест
        channel_name: Optional[str] = None
        if isinstance(info, dict):
            channel_name = info.get("channel") or info.get("uploader")
            if not channel_name:
                entries = info.get("entries") or []
                if entries:
                    e0 = entries[0]
                    channel_name = e0.get("channel") or e0.get("uploader")
        return sanitize_dir_name(channel_name or "channel")


def choose_best_thumb(meta: dict) -> Optional[Tuple[str, str]]:
    # Возвращаем (url, ext)
    thumbs = meta.get("thumbnails") or []
    if not thumbs:
        # yt-dlp даёт также поле 'thumbnail'
        u = meta.get("thumbnail")
        if isinstance(u, str) and u:
            ext = os.path.splitext(u.split("?")[0])[1].lower().lstrip(".") or "jpg"
            return (u, ext)
        return None
    # Выбираем по максимальной ширине/весу
    def score(t: dict) -> int:
        w = t.get("width") or 0
        h = t.get("height") or 0
        pref = t.get("preference") or 0
        return (w or h or 0) * 1000 + pref

    best = max(thumbs, key=score)
    url = best.get("url") or best.get("__x_forwarded_url")
    if not url:
        return None
    ext = os.path.splitext(url.split("?")[0])[1].lower().lstrip(".") or "jpg"
    return (url, ext)


def sanitize_filename(name: str) -> str:
    # Аккуратно чистим заголовок для имени файла
    t = name.strip()
    t = re.sub(r"[\\/:*?\"<>|]+", "_", t)
    t = re.sub(r"\s+", " ", t).strip()
    # Немного ограничим длину
    if len(t) > 120:
        t = t[:118].rstrip() + "…"
    return t or "video"


def extract_top_n_video_entries(popular_url: str, n: int) -> List[dict]:
    opts = {
        "quiet": True,
        "skip_download": True,
        "extract_flat": True,
        "playlistend": n,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(popular_url, download=False)
        entries = []
        if isinstance(info, dict):
            entries = list(info.get("entries") or [])
        # Оставим только нужное
        compact = []
        for e in entries[:n]:
            if not isinstance(e, dict):
                continue
            vid = e.get("id")
            url = e.get("url") or e.get("webpage_url")
            title = e.get("title") or ""
            if vid and url:
                compact.append({"id": vid, "url": url, "title": title})
        return compact[:n]


def fetch_video_meta(url: str) -> dict:
    opts = {
        "quiet": True,
        "skip_download": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False)


def download_file(url: str, dest: Path, timeout: int = 30) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=64 * 1024):
                if chunk:
                    f.write(chunk)
        tmp.replace(dest)


def main() -> None:
    # Вход
    url_in = sys.argv[1] if len(sys.argv) > 1 else input("Вставьте URL канала YouTube: ").strip()
    if not url_in:
        raise SystemExit("URL не указан.")
    try:
        n_in = int(sys.argv[2]) if len(sys.argv) > 2 else int(input("Сколько превью скачать (число): ").strip())
    except ValueError:
        raise SystemExit("Ожидалось целое число.")
    n = max(1, n_in)

    t0 = _now_ms()
    popular_url = derive_popular_tab_url(url_in)
    print(f"➊ Таб: популярные → {popular_url}")

    # Имя канала и папка вывода
    t1 = _now_ms()
    channel_name = probe_channel_name(popular_url)
    dest_dir = Path("assets") / "images" / channel_name
    dest_dir.mkdir(parents=True, exist_ok=True)
    t2 = _now_ms()
    print(f"➋ Канал: {channel_name}  → папка: {dest_dir}  ({_format_ms(t2 - t1)})")

    # Список топ-N
    vids = extract_top_n_video_entries(popular_url, n)
    if not vids:
        raise SystemExit("Не удалось получить список видео.")

    print(f"➌ Найдено видео: {len(vids)} — начну загрузку превью…")

    # Скачивание превью по одному (метаданные на каждый ролик, чтобы взять лучший thumb)
    started = _now_ms()
    created: List[str] = []
    for i, item in enumerate(vids, start=1):
        meta = fetch_video_meta(item["url"])  # полные метаданные
        pick = choose_best_thumb(meta)
        title = sanitize_filename(item.get("title") or meta.get("title") or item["id"])
        if not pick:
            print(f"[{i}/{len(vids)}] Превью не найдено: {title}")
            continue
        url, ext = pick
        out_path = dest_dir / f"{title} [{item['id']}].{ext}"
        # Пропуск, если уже есть файл
        if out_path.exists():
            print(f"[{i}/{len(vids)}] Уже есть: {out_path.name}")
            created.append(out_path.name)
            continue
        try:
            download_file(url, out_path)
            created.append(out_path.name)
            pct = int(i * 100 / len(vids))
            print(f"[{i}/{len(vids)} {pct:3d}%] ✓ {out_path.name}")
        except Exception as e:
            print(f"[{i}/{len(vids)}] ✖ Ошибка скачивания: {title} — {e}")

    done = _now_ms()
    print(f"➍ Загрузка завершена ({_format_ms(done - started)}). Всего: {len(created)}")

    # Чистый список созданных/найденных файлов
    if created:
        print("\nСозданные файлы:")
        for name in created:
            print(name)

    total = _now_ms() - t0
    print(f"Готово. Общее время: {_format_ms(total)}")


if __name__ == "__main__":
    try:
        main()
    except yt_dlp.utils.DownloadError as e:  # type: ignore
        sys.exit(f"yt-dlp error: {e}")
    except KeyboardInterrupt:
        sys.exit("Прервано пользователем")


