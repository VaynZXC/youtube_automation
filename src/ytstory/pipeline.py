import asyncio
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional, List, Tuple

import numpy as np

from .story import generate_outline, stream_section
from .tts import load_tts_model, synthesize_chunks, write_wav

# Ensure project root on sys.path to import top-level utilities (make_full_video)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


@dataclass
class PipelineConfig:
    topic: str
    target_words: int
    voice_path: str
    background_dir: str
    effect_path: str
    font_path: str
    highlight_rgb: Tuple[int, int, int] = (128, 0, 228)
    subtitle_mode: str = "default"  # default | animated | ass | none
    project_dir: Optional[str] = None
    # LLM / TTS
    llm_model: str = "llama3.2:3b"
    tts_model: str = "tts_models/multilingual/multi-dataset/xtts_v2"
    silence_ms: int = 200
    max_chars_per_chunk: int = 800
    # Limits
    test_mode: bool = False
    max_duration_sec: Optional[float] = None


class StageLogger:
    def __init__(self, name: str) -> None:
        self.name = name
        self.start = time.time()

    def done(self, extra: str = "") -> None:
        dt = time.time() - self.start
        msg = f"[{self.name}] done in {dt:.1f}s"
        if extra:
            msg += f" | {extra}"
        print(msg)


class AsyncPipeline:
    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.text_queue: asyncio.Queue[Optional[tuple[int, str]]] = asyncio.Queue(maxsize=16)
        self.audio_queue: asyncio.Queue[Optional[tuple[int, np.ndarray, int]]] = asyncio.Queue(maxsize=8)
        self._project_dir: Optional[str] = None
        self.story_txt_path: Optional[str] = None
        self.audio_wav_path: Optional[str] = None

    @property
    def project_dir(self) -> str:
        assert self._project_dir is not None
        return self._project_dir

    async def run(self) -> Tuple[str, str, str]:
        t_all = StageLogger("Pipeline")
        # Prepare project dir
        from make_full_video import find_next_project_dir  # type: ignore

        self._project_dir = self.cfg.project_dir or find_next_project_dir(base_dir="final", prefix="project")
        os.makedirs(self._project_dir, exist_ok=True)
        print(f"[setup] project_dir={self._project_dir}")

        prod = asyncio.create_task(self._producer())
        tts = asyncio.create_task(self._tts_consumer())
        asm = asyncio.create_task(self._audio_assembler())

        await asyncio.gather(prod, tts, asm)

        # When audio ready, build video
        assert self.audio_wav_path is not None
        video_path = await self._build_video(self.audio_wav_path)
        t_all.done()
        assert self.story_txt_path is not None
        return (self.story_txt_path, self.audio_wav_path, video_path)

    async def _producer(self) -> None:
        t = StageLogger("StoryProducer")
        # Compute outline quickly
        sections = max(8, min(20, round(self.cfg.target_words / 240)))
        outline = await asyncio.to_thread(generate_outline, self.cfg.topic, sections, self.cfg.llm_model)

        # Stream each section and split by incoming chunks; flush paragraphs
        chunk_index = 0
        parts: List[str] = []

        async def _emit(text: str) -> None:
            nonlocal chunk_index
            text = text.strip()
            if not text:
                return
            await self.text_queue.put((chunk_index, text))
            chunk_index += 1
            parts.append(text)

        for idx, title in enumerate(outline):
            buf = ""

            def _iter():
                yield from stream_section(
                    section_index=idx,
                    section_title=title,
                    outline_titles=outline,
                    target_words=max(180, min(400, round(self.cfg.target_words / len(outline)))),
                    model_name=self.cfg.llm_model,
                )

            for chunk, _stats in await asyncio.to_thread(lambda: list(_iter())):
                if chunk:
                    buf += chunk
                    # emit by paragraphs to reduce TTS latency
                    while "\n\n" in buf:
                        para, buf = buf.split("\n\n", 1)
                        await _emit(para)
            if buf.strip():
                await _emit(buf)

        # Save story text
        story_path = os.path.join(self.project_dir, "story.txt")
        self.story_txt_path = story_path
        await asyncio.to_thread(self._write_story_full, story_path, "\n\n".join(parts) + "\n")
        # signal end of text
        await self.text_queue.put(None)
        t.done()

    def _write_story_full(self, path: str, content: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

    async def _tts_consumer(self) -> None:
        t = StageLogger("TTSConsumer")
        # Load TTS once
        tts, _device = await asyncio.to_thread(load_tts_model, self.cfg.tts_model, None)

        async def synth_one(text: str) -> Tuple[np.ndarray, int]:
            return await asyncio.to_thread(
                synthesize_chunks,
                tts,
                [text],
                "en",
                self.cfg.voice_path,
                self.cfg.silence_ms,
                None,
                None,
            )

        active = 0
        while True:
            item = await self.text_queue.get()
            if item is None:
                break
            idx, text = item
            active += 1
            print(f"[TTS] scheduling chunk {idx}")
            audio, sr = await synth_one(text)
            await self.audio_queue.put((idx, audio, sr))
            self.text_queue.task_done()
            active -= 1
        await self.audio_queue.put(None)
        t.done()

    async def _audio_assembler(self) -> None:
        t = StageLogger("AudioAssembler")
        # Collect pieces in order
        pieces: List[Tuple[int, np.ndarray]] = []
        sample_rate = 24000
        story_parts: List[Tuple[int, str]] = []

        while True:
            item = await self.audio_queue.get()
            if item is None:
                break
            idx, audio, sr = item
            sample_rate = sr
            pieces.append((idx, audio))
            # mirror text snapshot into story file for visibility (not strict order)
            story_parts.append((idx, f"[chunk {idx}]\n"))
            print(f"[Assembler] received audio chunk {idx}")

        if pieces:
            pieces.sort(key=lambda x: x[0])
            audio = np.concatenate([p for _, p in pieces], dtype=np.float32)
        else:
            audio = np.zeros(1, dtype=np.float32)

        out_wav = os.path.join(self.project_dir, "story.wav")
        await asyncio.to_thread(write_wav, out_wav, audio, sample_rate)
        self.audio_wav_path = out_wav
        # Append basic marker to story.txt
        try:
            if self.story_txt_path:
                with open(self.story_txt_path, "a", encoding="utf-8") as f:
                    f.write("\n")
        except Exception:
            pass
        t.done(f"chunks={len(pieces)}")

    async def _build_video(self, audio_path: str) -> str:
        t = StageLogger("VideoBuilder")
        # Reuse build_video from make_full_video to avoid duplicate logic
        from make_full_video import build_video  # type: ignore

        video_out = os.path.join(self.project_dir, "video.mp4")
        await asyncio.to_thread(
            build_video,
            audio_path,
            self.cfg.background_dir,
            self.cfg.effect_path,
            self.cfg.font_path,
            self.cfg.highlight_rgb,
            video_out,
            self.cfg.max_duration_sec if self.cfg.test_mode else None,
            self.cfg.subtitle_mode,
            self.project_dir,
        )
        t.done()
        return video_out


async def run_pipeline(cfg: PipelineConfig) -> Tuple[str, str, str]:
    return await AsyncPipeline(cfg).run()


