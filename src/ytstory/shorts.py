import time
from typing import Optional

from .llm import chat


SYSTEM_PROMPT_SHORT = (
    "You are a master of ultra-hooked short-form storytelling for TikTok/YouTube Shorts. "
    "Audience: broad, mobile-first, distracted. Language: English. Voice: first-person. "
    "Tone: gripping, cinematic, emotional. Keep it TTS-ready: plain text only."
)


def generate_hooked_short(
    topic: str,
    target_words: int = 150,
    model_name: str = "llama3.2:3b",
    narrator_preference: Optional[str] = None,
) -> str:
    """Generate a 60s, hook-first script (about 120–180 words) with a mid-twist.

    Constraints:
    - Hook in the first 1–2 lines (start mid-action or shocking fact)
    - Tight pacing, vivid images, short sentences; no headings/lists/meta
    - One clear conflict, one surprising mini-twist around the middle
    - End with a reflective beat or an intriguing question
    - Return ONLY TTS-ready text
    """
    # Guard rails on length; Shorts ~ 60s → ~140–170 words (slow, emotional delivery)
    min_w = max(120, int(target_words * 0.8))
    max_w = min(180, int(target_words * 1.2))
    if min_w > max_w:
        min_w, max_w = 120, 180

    pref = ""
    if narrator_preference and narrator_preference.lower() in ("male", "female"):
        pref = f"Use a {narrator_preference.lower()} narrator, first person. "

    user_prompt = (
        f"Write a gripping 60-second first-person story about: {topic}. "
        f"{pref}Hard-hook in the first 2 lines. One conflict and a twist mid-way. "
        f"Short, punchy sentences; cinematic details; natural pauses with ellipses (…). "
        f"Target {target_words} words; strictly between {min_w} and {max_w} words. "
        f"No headings, no lists, no numbers, no meta. Return only the story text."
    )

    t0 = time.time()
    text = chat(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_SHORT},
            {"role": "user", "content": user_prompt},
        ],
        model=model_name,
        temperature=0.7,
        num_predict=600,
        timeout=120,
        options={"num_ctx": 1024},
    )
    # Minimal cleanup
    return text.strip() + "\n"


