"""YouTube Data API v3 OAuth authentication and resumable video uploader."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

YOUTUBE_UPLOAD_SCOPE = "https://www.googleapis.com/auth/youtube.upload"
YOUTUBE_FULL_SCOPE = "https://www.googleapis.com/auth/youtube"
BRAILLE_BLANK = "\u2800"
PrivacyStatus = Literal["private", "unlisted", "public"]


@dataclass(frozen=True)
class UploadConfig:
    """Parameters for a YouTube video upload."""

    video_path: Path
    title: str
    description: str = ""
    tags: tuple[str, ...] = ()
    category_id: str = "10"  # Music
    privacy_status: PrivacyStatus = "private"
    thumbnail_path: Path | None = None
    playlist_name: str = ""
    client_secret_path: Path = Path("client_secret.json")
    token_path: Path = Path("token.json")


@dataclass(frozen=True)
class UploadResult:
    """Result of an upload (or dry-run simulation)."""

    video_id: str | None
    url: str | None
    dry_run: bool
    payload: dict
    thumbnail_uploaded: bool = False
    thumbnail_warning: str | None = None
    playlist_id: str | None = None
    playlist_warning: str | None = None


def get_youtube_credentials(
    client_secret_path: Path = Path("client_secret.json"),
    token_path: Path = Path("token.json"),
    *,
    require_playlist_scope: bool = False,
) -> Credentials:
    """Load, refresh, or interactively authorize OAuth2 credentials for YouTube uploads."""
    creds: Credentials | None = None
    scopes = [YOUTUBE_FULL_SCOPE] if require_playlist_scope else [YOUTUBE_UPLOAD_SCOPE, YOUTUBE_FULL_SCOPE]

    if token_path.exists():
        # Preserve the scopes stored in token.json so existing upload tokens keep working
        raw_token = json.loads(token_path.read_text(encoding="utf-8"))
        token_scopes = raw_token.get("scopes") or [YOUTUBE_UPLOAD_SCOPE]
        creds = Credentials.from_authorized_user_file(str(token_path), token_scopes)

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            token_path.write_text(creds.to_json(), encoding="utf-8")
            return creds
        except RefreshError:
            # Google Cloud apps in Testing mode expire refresh tokens every 7 days.
            creds = None

    if not client_secret_path.exists():
        raise FileNotFoundError(
            f"OAuth client secret file not found at '{client_secret_path}'. "
            "Download it from Google Cloud Console -> Credentials."
        )

    flow = InstalledAppFlow.from_client_secrets_file(str(client_secret_path), scopes)
    creds = flow.run_local_server(port=0)
    token_path.write_text(creds.to_json(), encoding="utf-8")
    return creds


def build_upload_body(config: UploadConfig) -> dict:
    """Construct the YouTube videos().insert request body."""
    title = config.title.strip() if config.title.strip() else BRAILLE_BLANK
    return {
        "snippet": {
            "title": title[:100],
            "description": config.description,
            "tags": list(config.tags),
            "categoryId": config.category_id,
        },
        "status": {
            "privacyStatus": config.privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }


def upload_video(
    config: UploadConfig,
    *,
    dry_run: bool = False,
    progress_cb: Callable[[int], None] | None = None,
) -> UploadResult:
    """Upload a rendered MP4 (and optional thumbnail) to YouTube, or simulate in dry-run."""
    if not config.video_path.exists():
        raise FileNotFoundError(f"Video file not found: {config.video_path}")

    body = build_upload_body(config)
    if dry_run:
        return UploadResult(
            video_id=None,
            url=None,
            dry_run=True,
            payload=body,
        )

    creds = get_youtube_credentials(
        client_secret_path=config.client_secret_path,
        token_path=config.token_path,
    )
    youtube = build("youtube", "v3", credentials=creds)

    media = MediaFileUpload(
        str(config.video_path),
        mimetype="video/mp4",
        chunksize=8 * 1024 * 1024,
        resumable=True,
    )
    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
    )

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status and progress_cb is not None:
            progress_cb(int(status.progress() * 100))

    video_id = response["id"]
    thumb_ok = False
    thumb_warn: str | None = None

    if config.thumbnail_path and config.thumbnail_path.exists():
        try:
            youtube.thumbnails().set(
                videoId=video_id,
                media_body=MediaFileUpload(str(config.thumbnail_path), mimetype="image/jpeg"),
            ).execute()
            thumb_ok = True
        except HttpError as exc:
            thumb_warn = (
                f"Video uploaded, but setting custom thumbnail failed ({exc.resp.status}). "
                "Verify your YouTube account phone number in YouTube Studio to enable custom thumbnails."
            )

    playlist_id: str | None = None
    playlist_warn: str | None = None
    if config.playlist_name.strip():
        try:
            playlist_id = _ensure_and_add_playlist(
                youtube,
                video_id=video_id,
                playlist_title=config.playlist_name.strip(),
                privacy_status=config.privacy_status,
            )
        except HttpError as exc:
            playlist_warn = (
                f"Playlist '{config.playlist_name}' skipped ({exc.resp.status}). "
                "Delete token.json and re-authorize once to grant playlist management scope."
            )

    return UploadResult(
        video_id=video_id,
        url=f"https://www.youtube.com/watch?v={video_id}",
        dry_run=False,
        payload=body,
        thumbnail_uploaded=thumb_ok,
        thumbnail_warning=thumb_warn,
        playlist_id=playlist_id,
        playlist_warning=playlist_warn,
    )


def _ensure_and_add_playlist(
    youtube,
    *,
    video_id: str,
    playlist_title: str,
    privacy_status: PrivacyStatus,
) -> str:
    """Find an existing channel playlist by title or create one, then insert video_id."""
    resp = youtube.playlists().list(part="snippet", mine=True, maxResults=50).execute()
    playlist_id: str | None = None
    for item in resp.get("items", []):
        if item.get("snippet", {}).get("title", "").lower() == playlist_title.lower():
            playlist_id = item["id"]
            break

    if playlist_id is None:
        created = (
            youtube.playlists()
            .insert(
                part="snippet,status",
                body={
                    "snippet": {"title": playlist_title},
                    "status": {"privacyStatus": privacy_status},
                },
            )
            .execute()
        )
        playlist_id = created["id"]

    youtube.playlistItems().insert(
        part="snippet",
        body={
            "snippet": {
                "playlistId": playlist_id,
                "resourceId": {"kind": "youtube#video", "videoId": video_id},
            }
        },
    ).execute()
    return playlist_id


def load_upload_config_from_metadata(
    metadata_path: Path,
    *,
    blank_title: bool = False,
    empty_description: bool = False,
    privacy_status: PrivacyStatus = "private",
    client_secret_path: Path = Path("client_secret.json"),
    token_path: Path = Path("token.json"),
) -> UploadConfig:
    """Create an UploadConfig from a build_video_bundle metadata JSON file."""
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    title = BRAILLE_BLANK if blank_title else (data.get("title") or BRAILLE_BLANK)
    description = "" if empty_description else data.get("description", "")
    thumb_str = data.get("thumbnail_path")
    thumb_path = Path(thumb_str) if thumb_str else None
    return UploadConfig(
        video_path=Path(data["video_path"]),
        title=title,
        description=description,
        tags=tuple(data.get("tags", [])),
        privacy_status=privacy_status,
        thumbnail_path=thumb_path,
        playlist_name=data.get("playlist_name", ""),
        client_secret_path=client_secret_path,
        token_path=token_path,
    )
