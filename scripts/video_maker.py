import os
import random
import whisper
import re
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from moviepy.video.io.VideoFileClip import VideoFileClip
from moviepy.audio.io.AudioFileClip import AudioFileClip
from moviepy.video.compositing.concatenate import concatenate_videoclips
from moviepy.video.VideoClip import TextClip, ColorClip, ImageClip
from moviepy.video.compositing.CompositeVideoClip import CompositeVideoClip
from moviepy.video.tools.subtitles import SubtitlesClip
from moviepy.config import change_settings
from moviepy.video.fx.resize import resize

# ─── paths / settings ────────────────────────────────────────────────────────
audio_folder   = "assets/audio"
video_folder   = r"assets/videos/walking"
output_folder  = "final"
FONT_PATH      = "assets/fonts/Impact.ttf"       # тот же .ttf, что используем в TextClip

Image.ANTIALIAS = Image.LANCZOS
change_settings({"IMAGEMAGICK_BINARY":
                 r"C:\\Program Files\\ImageMagick-6.9.13-26-portable-Q16-x64\\convert.exe"})

model = whisper.load_model("medium")

# ─── fast PIL size helper ────────────────────────────────────────────────────
_font_cache = {}
def measure_word(word: str, size: int, stroke: int = 0):
    key = (size, stroke)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(FONT_PATH, size)
    font = _font_cache[key]
    bbox = font.getbbox(word, stroke_width=stroke)  # (x0,y0,x1,y1)
    w = bbox[2] - bbox[0] + stroke * 2
    h = bbox[3] - bbox[1] + stroke * 2
    return w, h

# ─── subtitle generator (word‑level) ─────────────────────────────────────────
def generate_subtitles(path):
    out, subs = model.transcribe(path, word_timestamps=True), []
    for seg in out["segments"]:
        s0, s1 = seg["start"], seg["end"]
        if s1 <= s0:
            continue

        if "words" in seg:
            words = [w["word"].strip().upper()
                     for w in seg["words"] if w["word"].strip()]
            times = [(w["start"], w["end"])
                     for w in seg["words"] if w["word"].strip()]
        else:  # fallback: equal slices
            words = [w.upper() for w in re.findall(r"\b\w+\b|[.,!?;]", seg["text"])]
            if not words:
                continue
            step  = (s1 - s0) / len(words)
            times = [(s0 + i*step, s0 + (i+1)*step) for i in range(len(words))]

        base = times[0][0]
        rel  = [(a-base, b-base) for a, b in times]

        for i in range(0, len(words), 5):
            chunk_w, chunk_t = words[i:i+5], rel[i:i+5]
            if not chunk_t:
                continue
            sub_s = s0 + chunk_t[0][0]
            sub_e = s0 + chunk_t[-1][1]
            rel_t = [(a - chunk_t[0][0], b - chunk_t[0][0]) for a, b in chunk_t]

            subs.append(((sub_s, sub_e),
                         (" ".join(chunk_w), tuple(chunk_w), tuple(rel_t), sub_s, sub_e)))
    return subs

# ─── main assembly ───────────────────────────────────────────────────────────
# ─── main assembly ───────────────────────────────────────────────────────────
def create_video(audio_file: str):
    a_path = os.path.join(audio_folder, audio_file)
    audio  = AudioFileClip(a_path)
    a_dur  = audio.duration

    # базовый фон‑бэкграунд
    vids  = [f for f in os.listdir(video_folder) if f.endswith((".mp4", ".avi"))]
    clips = [VideoFileClip(os.path.join(video_folder, v))
             for v in random.sample(vids, min(3, len(vids)))]
    bg = concatenate_videoclips(
            clips * (int(a_dur / sum(c.duration for c in clips)) + 1)
         ).subclip(0, a_dur)

    # ─── vintage overlay («screen») ────────────────────────────────────
    eff_path = os.path.join("assets", "effects", "vintage.mp4")
    if not os.path.isfile(eff_path):
        raise FileNotFoundError("effects/vintage.mp4 не найден")

    eff_src = VideoFileClip(eff_path, audio=False)
    if eff_src.duration < a_dur:                              # зацикливаем
        loops = int(a_dur / eff_src.duration) + 1
        eff_src = concatenate_videoclips([eff_src] * loops)
    eff_src = eff_src.subclip(0, a_dur).fx(resize, bg.size)

    eff_mask  = eff_src.to_mask()               # яркость → альфа (screen)
    eff_white = (ColorClip(bg.size, color=(255, 255, 255))
                 .set_duration(a_dur)
                 .set_mask(eff_mask))           # белый «шум» поверх

    # ─── сабы ──────────────────────────────────────────────────────────
    subs_data = generate_subtitles(a_path)

    def factory(pack):
        # однострочный случай
        if isinstance(pack, str):
            return TextClip(pack, font="Impact", fontsize=80,
                            color="white", method="label")

        subtitle_text, words, w_times, seg_s, seg_e = pack
        fs, font = 60, "Impact"
        sw, stroke_c = 2, "black"
        hl_color = (128, 0, 228)
        max_w, line_h = bg.w * 0.9, fs * 1.25
        pad_x, pad_y  = 18, 12
        min_scale = 0.96

        space_w, _ = measure_word(" ", fs, sw)
        lines, cur = [], []
        for w in words:
            test = sum(measure_word(t, fs, sw)[0] for t in cur+[w]) + space_w*len(cur)
            if test > max_w:
                lines.append(cur); cur=[w]
            else:
                cur.append(w)
        if cur: lines.append(cur)

        txt_clips, bg_clips, y = [], [], 0
        gidx = 0
        for ln in lines:
            objs = []
            for w in ln:
                rel_s, rel_e = w_times[gidx]
                tclip = TextClip(w, font=font, fontsize=fs, color="white",
                                 stroke_color=stroke_c, stroke_width=sw, method="label")
                objs.append(dict(txt=tclip, w=tclip.w, h=tclip.h,
                                 rel_s=rel_s, rel_e=rel_e, word=w))
                gidx += 1

            line_w = sum(o["w"] for o in objs) + space_w*(len(objs)-1)
            x = (max_w - line_w)/2

            for o in objs:
                txt_clips.append(o["txt"].set_position((x, y)))

                even   = lambda n: n + (n % 2)
                base_w = even(int(np.ceil((o["w"] + pad_x)/min_scale)))
                base_h = even(int(np.ceil((o["h"] + pad_y)/min_scale)))
                radius = int(base_h * 0.30)

                mask = Image.new("L", (base_w, base_h), 0)
                ImageDraw.Draw(mask).rounded_rectangle(
                    (0, 0, base_w, base_h), radius=radius, fill=255
                )
                bg_rect = ColorClip((base_w, base_h), color=hl_color)\
                          .set_mask(ImageClip(np.array(mask)/255.0, ismask=True))

                dur = o["rel_e"] - o["rel_s"]
                def zoom(t, d): p=t/d; return min_scale + (1-min_scale)*(p if p<.5 else 1-p)
                size_fn = lambda t, d=dur, bw=base_w, bh=base_h: (
                    int(bw*zoom(t,d)), int(bh*zoom(t,d))
                )
                cx, cy = x + o["w"]/2, y + o["h"]/2
                bg_rect = (bg_rect.fx(resize, size_fn)
                           .set_position(lambda t,cx=cx,cy=cy,sf=size_fn:
                                         (cx-sf(t)[0]/2, cy-sf(t)[1]/2))
                           .set_start(seg_s + o["rel_s"])
                           .set_duration(dur))
                bg_clips.append(bg_rect)

                x += o["w"] + space_w
            y += line_h

        return CompositeVideoClip(bg_clips + txt_clips,
                                   size=(int(max_w), int(y)))

    subtitles = SubtitlesClip(subs_data, factory).set_position(("center", "center"))

    final = CompositeVideoClip([
                bg.set_audio(audio),   # основной видеоряд
                eff_white,             # винтаж‑эффект (screen)
                subtitles              # субтитры
            ])

    os.makedirs(output_folder, exist_ok=True)
    out_path = os.path.join(output_folder, audio_file.rsplit(".", 1)[0] + ".mp4")
    # Пытаемся сначала NVENC (GPU), затем откатываемся на CPU libx264
    try:
        final.write_videofile(
            out_path,
            codec="h264_nvenc",
            audio_codec="aac",
            fps=30,
            preset="p1",
            ffmpeg_params=["-cq", "23", "-bf", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
    except Exception:
        final.write_videofile(
            out_path,
            codec="libx264",
            audio_codec="aac",
            fps=30,
            preset="ultrafast",
            ffmpeg_params=["-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
    print("✓ Готово:", out_path)


# ─── batch run ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    for f in os.listdir(audio_folder):
        if f.lower().endswith((".mp3", ".wav")):
            create_video(f)


