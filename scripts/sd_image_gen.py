import os
import sys
import re
import json
import math
import argparse
from typing import List, Optional

# Ensure project root is on sys.path when the script is invoked from anywhere
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

# Route Hugging Face caches to the project drive to avoid filling system drive
CACHE_ROOT = os.path.join(PROJECT_ROOT, ".cache")
os.makedirs(CACHE_ROOT, exist_ok=True)
os.environ.setdefault("HF_HOME", os.path.join(CACHE_ROOT, "huggingface"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(CACHE_ROOT, "transformers"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Reuse local LLM client (Ollama)
from ytstory.llm import chat


def find_latest_project_dir(base_dir: str = "final", prefix: str = "project") -> Optional[str]:
    """Return the most recent project directory like final/projectN or None."""
    if not os.path.isdir(base_dir):
        return None
    max_n: int = -1
    best: Optional[str] = None
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    for name in os.listdir(base_dir):
        p = os.path.join(base_dir, name)
        if not os.path.isdir(p):
            continue
        m = pat.match(name)
        if m:
            try:
                n = int(m.group(1))
            except ValueError:
                continue
            if n > max_n:
                max_n, best = n, p
    return best


def read_story_beginning(story_path: str, max_chars: int = 1800) -> str:
    with open(story_path, "r", encoding="utf-8") as f:
        text = f.read()
    if not text.strip():
        raise SystemExit(f"Story is empty: {story_path}")
    # Skip title line if present to go straight to content
    lines = text.splitlines()
    if lines and lines[0].lower().startswith("title:"):
        lines = lines[1:]
        while lines and not lines[0].strip():
            lines = lines[1:]
    content = "\n".join(lines)
    return content[:max_chars]


PROMPT_SYSTEM = (
    "You are a visual prompt engineer for Stable Diffusion. "
    "Given a story excerpt, craft exactly 5 concise, highly visual English prompts, each describing a distinct key scene "
    "(avoid spoilers beyond the excerpt). Use concrete nouns and visual details. Prefer photorealism if the scene is real-world.\n"
    "Return ONLY compact JSON array with 5 objects: [{\"prompt\": \"...\"}, ...]. No extra text."
)


PROMPT_USER_TEMPLATE = (
    "Story excerpt:\n"
    "-----\n"
    "{excerpt}\n"
    "-----\n"
    "Requirements:\n"
    "- 5 distinct scene prompts that match the excerpt (e.g., if 'wife' appears, include a wife in the scene that fits context).\n"
    "- English only. No line breaks in prompts. No character names unless generic.\n"
    "- Avoid explicit/NSFW, logos, text overlays.\n"
    "- Keep each prompt ~15-35 words.\n"
)


DEFAULT_NEGATIVE = (
    "lowres, text, watermark, logo, signature, extra fingers, mutated hands, deformed, bad anatomy, "
    "blurry, worst quality, low quality, jpeg artifacts, nsfw"
)


def make_image_prompts_from_text(excerpt: str, num: int = 5, model: str = "llama3.1:8b") -> List[str]:
    messages = [
        {"role": "system", "content": PROMPT_SYSTEM},
        {"role": "user", "content": PROMPT_USER_TEMPLATE.format(excerpt=excerpt)},
    ]
    out = chat(messages, model=model, temperature=0.4, num_predict=600)
    prompts: List[str] = []
    # Try JSON first
    try:
        data = json.loads(out)
        for item in data:
            if isinstance(item, dict) and "prompt" in item:
                s = str(item["prompt"]).strip()
                if s:
                    prompts.append(s)
    except Exception:
        # Fallback: split lines and take first N non-empty lines
        for line in out.splitlines():
            s = line.strip().strip("-").strip()
            if s:
                prompts.append(s)
    # Truncate/pad to exactly num
    prompts = [p for p in prompts if p][:num]
    if len(prompts) < num:
        prompts += [
            "A cinematic wide shot of a quiet suburban street at dusk, photorealistic, 35mm, soft ambient light"
        ] * (num - len(prompts))
    return prompts[:num]


def generate_images(
    prompts: List[str],
    out_dir: str,
    model_id: str = "runwayml/stable-diffusion-v1-5",
    device: Optional[str] = None,
    height: int = 768,
    width: int = 512,
    steps: int = 30,
    guidance: float = 7.5,
    negative_prompt: str = DEFAULT_NEGATIVE,
    seed: Optional[int] = None,
) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)

    import torch
    from diffusers import StableDiffusionPipeline, EulerAncestralDiscreteScheduler

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dtype = torch.float16 if (device == "cuda") else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        safety_checker=None,  # assume safe prompts; add checker if needed
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)

    # Enable xformers if available
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass

    # Keep aspect sane for v1.5 (multiples of 64)
    def snap64(x: int) -> int:
        return int(math.floor(x / 64) * 64)

    height, width = snap64(height), snap64(width)

    if seed is None:
        seed = 42

    results: List[str] = []
    for idx, p in enumerate(prompts, start=1):
        g = torch.Generator(device=device).manual_seed(seed + idx)
        image = pipe(
            prompt=p,
            negative_prompt=negative_prompt,
            num_inference_steps=steps,
            guidance_scale=guidance,
            height=height,
            width=width,
            generator=g,
        ).images[0]
        out_path = os.path.join(out_dir, f"img_{idx:03d}.png")
        image.save(out_path)
        results.append(out_path)
        print(f"Saved: {out_path}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate N Stable Diffusion images from the beginning of final/projectN/story.txt",
    )
    parser.add_argument("--project_dir", type=str, default=None, help="Path to final/projectN (if omitted, uses latest)")
    parser.add_argument("--num_images", type=int, default=5)
    parser.add_argument("--model_id", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--llm_model", type=str, default="llama3.1:8b")
    parser.add_argument("--device", type=str, choices=["cpu", "cuda"], default=None)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    project_dir = args.project_dir or find_latest_project_dir()
    if not project_dir or not os.path.isdir(project_dir):
        raise SystemExit("Project directory not found. Pass --project_dir like final/project6")

    story_path = os.path.join(project_dir, "story.txt")
    if not os.path.isfile(story_path):
        raise SystemExit(f"story.txt not found in {project_dir}")

    excerpt = read_story_beginning(story_path, max_chars=1800)
    prompts = make_image_prompts_from_text(excerpt, num=args.num_images, model=args.llm_model)

    images_dir = os.path.join(project_dir, "images")
    print(f"Generating {len(prompts)} images to: {images_dir}")
    generate_images(
        prompts=prompts,
        out_dir=images_dir,
        model_id=args.model_id,
        device=args.device,
        height=args.height,
        width=args.width,
        steps=args.steps,
        guidance=args.guidance,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


