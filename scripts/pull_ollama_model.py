import argparse
import json
import sys
import time
from typing import Iterator

import requests


def pull_model(name: str, host: str = "http://localhost:11434") -> Iterator[dict]:
    """Stream pull status events from Ollama's /api/pull endpoint.

    Yields parsed JSON events as dictionaries.
    """
    url = f"{host}/api/pull"
    with requests.post(url, json={"name": name}, stream=True, timeout=3600) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # Print raw line for debugging
                yield {"status": "raw", "detail": line}


def main() -> int:
    ap = argparse.ArgumentParser(description="Pull an Ollama model via HTTP API")
    ap.add_argument("--name", required=True, help="Model name, e.g. llama3.2:3b or llama3.1:8b")
    ap.add_argument("--host", default="http://localhost:11434", help="Ollama host URL")
    args = ap.parse_args()

    print(f"Pulling {args.name} from {args.host}…")
    last_status = None
    try:
        for ev in pull_model(args.name, args.host):
            last_status = ev
            if "status" in ev:
                msg = ev.get("status")
                progress = ev.get("completed", 0)
                total = ev.get("total", 0)
                if total:
                    pct = progress / total * 100
                    print(f"{msg} {progress}/{total} ({pct:.1f}%)")
                else:
                    print(msg)
            else:
                print(ev)
    except KeyboardInterrupt:
        print("Interrupted by user.")
        return 1
    except requests.HTTPError as e:
        print(f"HTTP error: {e}")
        return 2
    except requests.RequestException as e:
        print(f"Request error: {e}")
        return 3

    # Simple success heuristic
    if isinstance(last_status, dict) and last_status.get("status") == "success":
        print("Done.")
        return 0
    print("Completed with unknown status.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


