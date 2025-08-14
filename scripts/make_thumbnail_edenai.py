import argparse
import base64
import io
import math
from pathlib import Path
from typing import List, Tuple

import requests
from PIL import Image, ImageDraw, ImageFont, ImageChops, ImageOps


def _edenai_generate(api_key: str, prompt: str, resolution: str, providers: str = "openai") -> Image.Image:
    url = "https://api.edenai.run/v2/image/generation"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "providers": providers,
        "text": prompt,
        "resolution": resolution,
        "num_images": 1,
        "response_as_dict": True,
        "attributes_as_list": False,
        "show_original_response": False,
    }
    r = requests.post(url, json=payload, headers=headers, timeout=180)
    r.raise_for_status()
    data = r.json()
    # Find first item that has image url/base64
    def _extract_item(d: dict):
        # typical: { provider: { items: [ { image: ... } ] } }
        for v in d.values():
            if isinstance(v, dict):
                if "items" in v and isinstance(v["items"], list) and v["items"]:
                    return v["items"][0]
                # sometimes nested under 'result'/'data'
                for key in ("result", "data"):
                    if key in v and isinstance(v[key], dict):
                        if "items" in v[key] and isinstance(v[key]["items"], list) and v[key]["items"]:
                            return v[key]["items"][0]
        return None

    item = _extract_item(data)
    if item is None:
        # Some providers (e.g., openai) may return dict with 'items' nested differently or a direct URL/base64
        # Try to locate any plausible image field recursively
        def _find_first_image(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k in ("image", "image_url", "image_path", "image_resource_url", "b64_image", "image_base64") and isinstance(v, str):
                        return v
                    found = _find_first_image(v)
                    if found:
                        return found
            elif isinstance(obj, list):
                for v in obj:
                    found = _find_first_image(v)
                    if found:
                        return found
            return None
        any_img = _find_first_image(data)
        if any_img:
            item = {"image": any_img}
        else:
            raise RuntimeError(f"Unexpected EdenAI response: keys={list(data.keys())}")
    image_field = item.get("image") or item.get("image_url") or item.get("image_path") or item.get("image_resource_url")
    if image_field:
        if isinstance(image_field, str) and image_field.startswith("http"):
            img_bytes = requests.get(image_field, timeout=180).content
            return Image.open(io.BytesIO(img_bytes)).convert("RGB")
        # Treat non-URL string as base64
        b64 = image_field
    else:
        b64 = item.get("b64_image") or item.get("image_base64")
    if b64:
        if b64.startswith("data:image"):
            b64 = b64.split(",", 1)[-1]
        img_bytes = base64.b64decode(b64)
        return Image.open(io.BytesIO(img_bytes)).convert("RGB")
    raise RuntimeError("No image field in EdenAI item")


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> List[str]:
    words = text.strip().split()
    lines: List[str] = []
    cur: List[str] = []
    for w in words:
        test = (" ".join(cur + [w])).strip()
        w_px = draw.textlength(test, font=font)
        if w_px <= max_width or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines


def _draw_text_with_outline(draw: ImageDraw.ImageDraw, xy: Tuple[int, int], text: str, font: ImageFont.FreeTypeFont, fill: Tuple[int, int, int], outline: Tuple[int, int, int], stroke: int = 8, align: str = "left") -> None:
    draw.text(xy, text, font=font, fill=fill, stroke_width=stroke, stroke_fill=outline, align=align)


def _render_hook(img: Image.Image, hook: str, font_path: str, highlight_phrase: str | None = None) -> Image.Image:
    W, H = img.size
    draw = ImageDraw.Draw(img)
    # Text box on left 56% width
    box_w = int(W * 0.56)
    margin = int(W * 0.03)
    max_text_w = box_w - 2 * margin
    # Find font size to fit 3-4 lines max
    for fs in range(int(H * 0.22), 24, -2):
        font = ImageFont.truetype(font_path, fs)
        lines = _wrap_text(draw, hook.upper(), font, max_text_w)
        total_h = sum([font.getbbox(l)[3] - font.getbbox(l)[1] for l in lines]) + (len(lines) - 1) * int(fs * 0.18)
        if total_h <= H - 2 * margin and len(lines) <= 4:
            break
    y = (H - total_h) // 2
    white = (245, 245, 245)
    outline = (15, 15, 15)
    yellow = (245, 205, 70)
    for line in lines:
        # Highlight phrase (if provided) by drawing twice with different fill
        if highlight_phrase and highlight_phrase.upper() in line.upper():
            # Split around phrase
            up = line.upper()
            hp = highlight_phrase.upper()
            idx = up.find(hp)
            pre = line[:idx]
            mid = line[idx: idx + len(highlight_phrase)]
            post = line[idx + len(highlight_phrase):]
            x = margin
            for seg, col in ((pre, white), (mid, yellow), (post, white)):
                if not seg:
                    continue
                _draw_text_with_outline(draw, (x, y), seg, font, col, outline)
                x += int(draw.textlength(seg, font=font))
        else:
            _draw_text_with_outline(draw, (margin, y), line, font, white, outline)
        y += int(fs + fs * 0.18)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate YouTube thumbnail via Eden AI (+ optional text)")
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--hook", default="", help="Hook text to place on thumbnail; empty = no text")
    ap.add_argument("--style", default=(
        "dramatic comic illustration, portrait on right, empty space on left, high contrast, "+
        "dark vignette, clean vector shading, no watermark, no text"
    ))
    ap.add_argument("--highlight", default=None, help="Optional phrase to color in yellow")
    ap.add_argument("--providers", default="openai")
    ap.add_argument("--resolution", default="1792x1024", help="Provider-native size (OpenAI supports 1792x1024)")
    ap.add_argument("--out", default=str(Path("assets/images/thumbnail_edenai.png")))
    ap.add_argument("--font", default=str(Path("assets/fonts/Impact.ttf")))
    ap.add_argument("--image-only", action="store_true", help="Do not draw any text even if hook provided")
    ap.add_argument("--right-only", action="store_true", help="Compose final 1280x720 with subject confined to right box")
    ap.add_argument("--white-bg", action="store_true", help="Use pure white background (255,255,255) for canvas")
    ap.add_argument("--subject-scale", type=float, default=0.45, help="Right box width as fraction of canvas (0.1–0.5)")
    ap.add_argument("--fit-height", action="store_true", help="Scale subject to full canvas height (with margins)")
    ap.add_argument("--offset-x-pct", type=float, default=0.10, help="Horizontal offset from center to the right (0.0–0.4)")
    ap.add_argument("--fit-margin-y-pct", type=float, default=0.0, help="Top/bottom margin when fitting by height (0.0–0.2)")
    ap.add_argument("--overscan", type=float, default=1.02, help="Scale factor over canvas height to avoid white strip (>=1.0)")
    ap.add_argument("--mask-thr", type=int, default=245, help="Threshold for subject mask vs white background (0–255)")
    ap.add_argument("--flip-left", action="store_true", help="Mirror subject horizontally to force looking left")
    ap.add_argument("--autotrim-white", type=int, default=250, help="Trim near-white margins from generated image (0-255, -1 = off)")
    args = ap.parse_args()

    prompt = f"{args.style}. Provide composition with room for left-side text."
    bg = _edenai_generate(args.api_key, prompt, args.resolution, providers=args.providers)
    target_w, target_h = 1280, 720
    if args.right_only:
        # Compose: blank light canvas + subject image confined to right box (≤45%)
        bg_color = (255, 255, 255) if args.white_bg else (245, 245, 245)
        canvas = Image.new("RGB", (target_w, target_h), bg_color)
        bg_copy = bg.copy().convert("RGB")
        # Optional flip to enforce left-looking orientation
        if args.flip_left:
            bg_copy = ImageOps.mirror(bg_copy)
        # Auto-trim near-white margins to keep subject tight
        if args.autotrim_white >= 0:
            thr = max(0, min(255, args.autotrim_white))
            diff = ImageChops.difference(bg_copy, Image.new("RGB", bg_copy.size, (255, 255, 255))).convert("L")
            mask = diff.point(lambda p, d=255 - thr: 255 if p > d else 0)
            bbox = mask.getbbox()
            if bbox:
                pad = 4
                x0, y0, x1, y1 = bbox
                x0 = max(0, x0 - pad)
                y0 = max(0, y0 - pad)
                x1 = min(bg_copy.width, x1 + pad)
                y1 = min(bg_copy.height, y1 + pad)
                bg_copy = bg_copy.crop((x0, y0, x1, y1))

        if args.fit_height:
            # Build subject mask to eliminate any residual background and guarantee pure white
            thr = max(0, min(255, args.mask_thr))
            diff = ImageChops.difference(bg_copy, Image.new("RGB", bg_copy.size, (255, 255, 255))).convert("L")
            subj_mask = diff.point(lambda p, d=255 - thr: 255 if p > d else 0)
            # Fit to height with margins
            margin_y = int(target_h * max(0.0, min(0.2, float(args.fit_margin_y_pct))))
            overscan = max(1.0, float(args.overscan))
            new_h = int(target_h * overscan) - 2 * margin_y
            new_w = max(1, int(bg_copy.width * (new_h / bg_copy.height)))
            bg_resized = bg_copy.resize((new_w, new_h), Image.LANCZOS)
            mask_resized = subj_mask.resize((new_w, new_h), Image.LANCZOS)
            # Slightly right from center
            offset = max(0.0, min(0.4, float(args.offset_x_pcnt if hasattr(args, 'offset_x_pcnt') else args.offset_x_pct)))
            center_x = int(target_w * (0.5 + offset))
            paste_x = max(0, min(target_w - new_w, center_x - new_w // 2))
            # Shift upward if overscan makes image taller than canvas so bottom touches
            excess_h = max(0, new_h - (target_h - 2 * margin_y))
            paste_y = margin_y - excess_h
            canvas.paste(bg_resized, (paste_x, paste_y), mask_resized)
            img = canvas
        else:
            scale = max(0.1, min(0.5, float(args.subject_scale)))
            box_w = int(target_w * scale)
            box_h = int(target_h * 0.92)
            margin = int(target_w * 0.03)
            bg_copy.thumbnail((box_w, box_h), Image.LANCZOS)
            paste_x = target_w - margin - bg_copy.width
            paste_y = (target_h - bg_copy.height) // 2
            canvas.paste(bg_copy, (paste_x, paste_y))
            img = canvas
    else:
        # Center-crop to 1280x720 (16:9)
        W, H = bg.size
        target_ratio = target_w / target_h
        cur_ratio = W / H
        if cur_ratio > target_ratio:
            new_w = int(H * target_ratio)
            x0 = (W - new_w) // 2
            bg = bg.crop((x0, 0, x0 + new_w, H))
        elif cur_ratio < target_ratio:
            new_h = int(W / target_ratio)
            y0 = (H - new_h) // 2
            bg = bg.crop((0, y0, W, y0 + new_h))
        img = bg.resize((target_w, target_h), Image.LANCZOS)

    # Optional text overlay
    if args.hook and not args.image_only:
        img = _render_hook(img, args.hook, args.font, highlight_phrase=args.highlight)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()


