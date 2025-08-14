import argparse
import base64
import time
from pathlib import Path

import requests


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate image via Eden AI API")
    p.add_argument("--api-key", type=str, required=True, help="Eden AI API key")
    p.add_argument("--prompt", type=str, default="a cute mushroom, macro photo, studio lighting")
    p.add_argument("--resolution", type=str, default="512x512")
    p.add_argument("--providers", type=str, default="stabilityai", help="Comma-separated providers")
    p.add_argument("--num-images", type=int, default=1)
    p.add_argument("--out", type=str, default=str(Path("assets/images/mushroom_edenai.png")))
    return p.parse_args()


def _save_image_item(item: dict, out_path: Path) -> None:
    # Eden AI providers return different keys. Try common ones.
    candidates = [
        item.get("image"),
        item.get("image_path"),
        item.get("image_url"),
        item.get("image_resource_url"),
        item.get("b64_image"),
        item.get("image_base64"),
    ]
    data = next((c for c in candidates if c), None)
    if data is None:
        raise RuntimeError(f"No image field in provider item: keys={list(item.keys())}")

    # URL or base64
    if isinstance(data, str) and data.startswith("http"):
        r = requests.get(data, timeout=120)
        r.raise_for_status()
        out_path.write_bytes(r.content)
        return

    # remove potential data URI prefix
    if isinstance(data, str) and data.startswith("data:image"):
        data = data.split(",", 1)[-1]

    raw = base64.b64decode(data)
    out_path.write_bytes(raw)


def main() -> None:
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    url = "https://api.edenai.run/v2/image/generation"
    headers = {
        "Authorization": f"Bearer {args.api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "providers": args.providers,
        "text": args.prompt,
        "resolution": args.resolution,
        "num_images": max(1, int(args.num_images)),
        # Useful flags from docs to normalize output
        "response_as_dict": True,
        "attributes_as_list": False,
        "show_original_response": False,
    }

    t0 = time.time()
    resp = requests.post(url, headers=headers, json=payload, timeout=180)
    resp.raise_for_status()
    data = resp.json()

    # pick first successful provider; EdenAI may return provider dict at top-level
    items = []
    provider_blocks = [v for v in data.values() if isinstance(v, dict)]
    for block in provider_blocks:
        if isinstance(block, dict):
            if "items" in block and isinstance(block["items"], list):
                items = block["items"]
                break
            # Some providers return single object under "result"/"data"
            for key in ("result", "data"):
                if key in block and isinstance(block[key], dict):
                    maybe = block[key]
                    if "items" in maybe and isinstance(maybe["items"], list):
                        items = maybe["items"]
                        break
            if items:
                break

    # Fallback: try recursive search for any URL/base64 field
    def _find_candidates(obj):
        c = []
        if isinstance(obj, dict):
            for v in obj.values():
                c.extend(_find_candidates(v))
        elif isinstance(obj, list):
            for v in obj:
                c.extend(_find_candidates(v))
        elif isinstance(obj, str):
            if obj.startswith("http") or obj.startswith("data:image"):
                c.append(obj)
            else:
                # crude base64 heuristic
                if len(obj) > 128 and all(ch.isalnum() or ch in "+/=\n\r-_.:" for ch in obj[:256]):
                    c.append(obj)
        return c

    if not items:
        candidates = _find_candidates(data)
        if candidates:
            # Save first candidate
            _save_image_item({"image": candidates[0]}, out_path)
        else:
            # dump for debugging
            dump = Path("final/edenai_last.json")
            dump.parent.mkdir(parents=True, exist_ok=True)
            dump.write_text(resp.text, encoding="utf-8")
            raise RuntimeError(f"Unexpected response shape: dumped raw JSON to {dump}")
    else:
        _save_image_item(items[0], out_path)

    print(f"Saved: {out_path}")
    print(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()


