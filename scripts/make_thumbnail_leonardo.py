import argparse
import io
import json
import os
from pathlib import Path
from typing import Optional

import requests
from PIL import Image


LEONARDO_BASE = "https://cloud.leonardo.ai/api/rest/v1"


def _read_info_field(project_dir: Path, key: str) -> Optional[str]:
    info_path = project_dir / "info.txt"
    if not info_path.exists():
        return None
    try:
        for line in info_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                if k.strip().lower() == key.lower():
                    return v.strip()
    except Exception:
        return None
    return None


def leonardo_generate_photoreal(
    api_key: str,
    prompt: str,
    width: int = 1024,
    height: int = 576,
    preset_style: str = "CINEMATIC",
    model_id: str = "aa77f04e-3eec-4034-9c07-d0f619684628",  # Leonardo Kino XL
) -> str:
    """Create a PhotoReal v2 generation and return generationId."""
    url = f"{LEONARDO_BASE}/generations"
    headers = {
        "accept": "application/json",
        "authorization": f"Bearer {api_key}",
        "content-type": "application/json",
    }
    payload = {
        "width": width,
        "height": height,
        "prompt": prompt,
        "negative_prompt": "watermark, logo, text, caption, subtitles, nsfw, deformed, worst quality, low quality",
        # PhotoReal v2 per docs
        "alchemy": True,
        "photoReal": True,
        "photoRealVersion": "v2",
        "presetStyle": preset_style,
        "modelId": model_id,
        "num_images": 1,
    }
    r = requests.post(url, headers=headers, json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()
    # The create call should include an sdGenerationJob.generationId
    # Some responses nest differently; best-effort fetch
    gen_id = (
        data.get("sdGenerationJob", {}).get("generationId")
        or data.get("generationId")
        or data.get("id")
    )
    if not gen_id:
        raise RuntimeError(f"Leonardo create generation: unexpected response keys={list(data.keys())}")
    return str(gen_id)


def leonardo_poll_generation(api_key: str, generation_id: str, timeout_sec: int = 180) -> dict:
    """Poll Get a Single Generation until images are ready. Returns the JSON."""
    url = f"{LEONARDO_BASE}/generations/{generation_id}"
    headers = {"accept": "application/json", "authorization": f"Bearer {api_key}"}
    import time

    t0 = time.time()
    while True:
        r = requests.get(url, headers=headers, timeout=60)
        r.raise_for_status()
        data = r.json()
        node = data.get("generations_by_pk") or data
        imgs = (node or {}).get("generated_images") or []
        status = (node or {}).get("status") or data.get("status")
        if imgs:
            return data
        if time.time() - t0 > timeout_sec:
            raise TimeoutError("Leonardo generation timed out")
        time.sleep(2.0)


def _download_first_image(data: dict) -> Image.Image:
    node = data.get("generations_by_pk") or data
    imgs = (node or {}).get("generated_images") or []
    if not imgs:
        raise RuntimeError("Leonardo generation has no images")
    url = imgs[0].get("url") or imgs[0].get("imageUrl") or imgs[0].get("src")
    if not url:
        raise RuntimeError("Leonardo image url not found in response")
    raw = requests.get(url, timeout=180).content
    return Image.open(io.BytesIO(raw)).convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate thumbnail via Leonardo PhotoReal v2 and save into project folder")
    ap.add_argument("--project", required=True, help="Path to project dir like final/project1")
    ap.add_argument("--api-key", default=os.getenv("LEONARDO_API_KEY"), help="Leonardo API key")
    ap.add_argument("--preset", default="CINEMATIC", help="PhotoReal preset style")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=576)
    args = ap.parse_args()

    if not args.api_key:
        raise SystemExit("Missing Leonardo API key. Pass --api-key or set LEONARDO_API_KEY.")

    project_dir = Path(args.project)
    project_dir.mkdir(parents=True, exist_ok=True)
    # Prefer scene description from info.txt (new key 'thumbnail_scene' or legacy 'Thumbnail Scene')
    prompt = (
        _read_info_field(project_dir, "thumbnail_scene")
        or _read_info_field(project_dir, "Thumbnail Scene")
        or _read_info_field(project_dir, "video_title")
        or _read_info_field(project_dir, "Topic")
    )
    if not prompt:
        raise SystemExit("Neither 'Thumbnail Scene' nor 'Topic' found in info.txt")

    gen_id = leonardo_generate_photoreal(
        api_key=args.api_key,
        prompt=prompt,
        width=args.width,
        height=args.height,
        preset_style=args.preset,
    )
    data = leonardo_poll_generation(args.api_key, gen_id)
    img = _download_first_image(data)

    out_path = project_dir / "thumbnail.png"
    img.save(out_path)
    print(json.dumps({"project": str(project_dir), "thumbnail": str(out_path), "generationId": gen_id}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


