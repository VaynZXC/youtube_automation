import os
import sys
import time
import argparse
from typing import Optional

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]


def _find_project_root(start_dir: str) -> str:
    cur = os.path.abspath(start_dir)
    for _ in range(6):
        if os.path.isdir(os.path.join(cur, "src", "ytstory")) or os.path.isdir(os.path.join(cur, "assets")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return os.path.abspath(start_dir)


PROJECT_ROOT = _find_project_root(os.path.dirname(__file__))


def _read_info(project_dir: str) -> dict:
    info = {}
    path = os.path.join(project_dir, "info.txt")
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        info[k.strip().lower()] = v.strip()
        except Exception:
            pass
    return info


def _default_title_from_info(info: dict, project_dir: str) -> str:
    title = info.get("video_title") or info.get("topic") or os.path.basename(project_dir)
    return title.strip() if isinstance(title, str) else str(title)


def _default_description(info: dict) -> str:
    lines = []
    topic = info.get("topic")
    if topic:
        lines.append(f"Topic: {topic}")
    scene = info.get("thumbnail_scene")
    if scene:
        lines.append(f"Thumbnail scene: {scene}")
    narrator = info.get("narrator")
    if narrator:
        lines.append(f"Narrator: {narrator}")
    return "\n".join(lines)


def _load_youtube_service(client_secret_path: str, token_path: str):
    from google_auth_oauthlib.flow import InstalledAppFlow  # type: ignore
    from google.oauth2.credentials import Credentials  # type: ignore
    from googleapiclient.discovery import build  # type: ignore

    creds = None
    if os.path.isfile(token_path):
        try:
            creds = Credentials.from_authorized_user_file(token_path, SCOPES)
        except Exception:
            creds = None
    if not creds or not creds.valid:
        if creds and hasattr(creds, "expired") and creds.expired and getattr(creds, "refresh_token", None):
            try:
                from google.auth.transport.requests import Request  # type: ignore
                creds.refresh(Request())
            except Exception:
                creds = None
        if not creds:
            flow = InstalledAppFlow.from_client_secrets_file(client_secret_path, SCOPES)
            # Non-localhost flow is more robust on Windows PowerShell
            creds = flow.run_local_server(port=0)
        with open(token_path, "w", encoding="utf-8") as token:
            token.write(creds.to_json())
    service = build("youtube", "v3", credentials=creds)
    return service


def upload_video(
    project: str,
    client_secret_path: Optional[str] = None,
    token_path: Optional[str] = None,
    privacy_status: str = "private",
    tags: Optional[list[str]] = None,
) -> str:
    project_dir = project if os.path.isabs(project) else os.path.join(PROJECT_ROOT, project)
    if not os.path.isdir(project_dir):
        raise FileNotFoundError(f"Project not found: {project_dir}")
    video_path = os.path.join(project_dir, "video.mp4")
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    info = _read_info(project_dir)
    title = _default_title_from_info(info, project_dir)
    description = _default_description(info)

    # discover tokens
    tokens_root = os.path.join(PROJECT_ROOT, "channels", "tokens")
    client_secret_path = client_secret_path or os.path.join(tokens_root, "youtube_client_secret.json")
    token_path = token_path or os.path.join(tokens_root, "youtube_token.json")
    if not os.path.isfile(client_secret_path):
        raise FileNotFoundError(
            f"YouTube OAuth client secret not found: {client_secret_path}\n"
            f"Put your OAuth client JSON to channels/tokens/youtube_client_secret.json"
        )

    service = _load_youtube_service(client_secret_path, token_path)

    body = {
        "snippet": {
            "title": title[:100],
            "description": description[:5000],
            "categoryId": "24",  # 24 = Entertainment
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }
    if tags:
        body["snippet"]["tags"] = tags[:500]

    from googleapiclient.http import MediaFileUpload  # type: ignore

    media = MediaFileUpload(video_path, chunksize=8 * 1024 * 1024, resumable=True, mimetype="video/mp4")
    request = service.videos().insert(part=",".join(body.keys()), body=body, media_body=media)

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            pct = int(status.progress() * 100)
            print(f"Uploading… {pct}%", end="\r", flush=True)
        time.sleep(0.05)
    print("\nUpload complete.")

    video_id = response.get("id")
    if not video_id:
        raise RuntimeError(f"Upload failed: {response}")

    # Set thumbnail if exists
    thumb_path = os.path.join(project_dir, "thumbnail.png")
    if os.path.isfile(thumb_path):
        try:
            thumb_media = MediaFileUpload(thumb_path, mimetype="image/png")
            service.thumbnails().set(videoId=video_id, media_body=thumb_media).execute()
        except Exception:
            pass

    return video_id


def main() -> int:
    ap = argparse.ArgumentParser(description="Upload a project's video.mp4 to YouTube")
    ap.add_argument("project", help="Path like final/project2 or absolute project dir")
    ap.add_argument("--privacy", default="private", choices=["private", "unlisted", "public"], help="Video privacy")
    ap.add_argument("--client_secret", default=None, help="Path to OAuth client secret JSON")
    ap.add_argument("--token", default=None, help="Path to OAuth token JSON (will be created on first run)")
    ap.add_argument("--tags", default=None, help="Comma-separated tags")
    args = ap.parse_args()

    tags = [t.strip() for t in (args.tags.split(",") if args.tags else []) if t.strip()]
    vid = upload_video(
        project=args.project,
        client_secret_path=args.client_secret,
        token_path=args.token,
        privacy_status=args.privacy,
        tags=tags or None,
    )
    print(f"YouTube video ID: {vid}")
    print(f"Link: https://www.youtube.com/watch?v={vid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


