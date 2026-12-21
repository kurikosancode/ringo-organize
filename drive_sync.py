#!/usr/bin/env python3
"""Upload a sorted output folder to Google Drive (flat category layout).

Layout on Drive:  Ringo/<Category>/<filename>   (flat, as requested)

Auth (first run only):
  1. Create an OAuth "Desktop app" client in Google Cloud Console.
  2. Download its JSON and save it as credentials.json in this folder.
  3. Run once -> browser opens -> approve -> drive_token.json is saved
     (local only; add both to .gitignore, never share them).

Usage:
  python drive_sync.py --auth                 # one-time browser approval
  python drive_sync.py --folder sorted_v7     # upload (skips already-present)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
CREDENTIALS = PROJECT_DIR / "credentials.json"
TOKEN = PROJECT_DIR / "drive_token.json"
ROOT_FOLDER_NAME = "Ringo"
SCOPES = ["https://www.googleapis.com/auth/drive.file"]

EXCLUDE_DIRS = {"_frames", "__pycache__"}


def get_service():
    """Drive API service, running OAuth flow on first use."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    creds = None
    if TOKEN.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN), SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not CREDENTIALS.exists():
                raise FileNotFoundError(
                    f"{CREDENTIALS} not found. Create an OAuth Desktop-app "
                    "client at https://console.cloud.google.com/apis/credentials "
                    "and save its JSON as credentials.json in this folder.")
            from google_auth_oauthlib.flow import InstalledAppFlow
            flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS), SCOPES)
            creds = flow.run_local_server(port=0)
        with TOKEN.open("w", encoding="utf-8") as fh:
            fh.write(creds.to_json())
    return build("drive", "v3", credentials=creds)


def find_folder(service, name: str, parent_id: str | None = None) -> str | None:
    q = (f"name = '{name}' and mimeType = 'application/vnd.google-apps.folder' "
         f"and trashed = false")
    if parent_id:
        q += f" and '{parent_id}' in parents"
    resp = service.files().list(q=q, fields="files(id,name)").execute()
    files = resp.get("files", [])
    return files[0]["id"] if files else None


def ensure_folder(service, name: str, parent_id: str | None = None) -> str:
    existing = find_folder(service, name, parent_id)
    if existing:
        return existing
    body = {"name": name, "mimeType": "application/vnd.google-apps.folder"}
    if parent_id:
        body["parents"] = [parent_id]
    created = service.files().create(body=body, fields="id").execute()
    return created["id"]


def list_folder_files(service, folder_id: str) -> dict[str, int | None]:
    """Map filename -> size in bytes (None when Drive omits size)."""
    files: dict[str, int | None] = {}
    page_token = None
    while True:
        resp = service.files().list(
            q=f"'{folder_id}' in parents and trashed = false",
            fields="nextPageToken,files(name,size)",
            pageToken=page_token,
        ).execute()
        for f in resp.get("files", []):
            size = f.get("size")
            files[f["name"]] = int(size) if size else None
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return files


def upload_folder(local_root: Path) -> dict:
    """Upload category subfolders to Ringo/<Category>/ (flat).

    Returns counts: uploaded / skipped (already on Drive) / failed.
    """
    from googleapiclient.http import MediaFileUpload

    service = get_service()
    root_id = ensure_folder(service, ROOT_FOLDER_NAME)
    counts = {"uploaded": 0, "skipped": 0, "failed": 0}
    for cat_dir in sorted(p for p in local_root.iterdir()
                          if p.is_dir() and p.name not in EXCLUDE_DIRS):
        drive_cat = ensure_folder(service, cat_dir.name, root_id)
        existing = list_folder_files(service, drive_cat)
        for file_path in sorted(p for p in cat_dir.iterdir() if p.is_file()):
            # Skip only when a same-named remote file has the same size;
            # a size mismatch means the local file changed since upload.
            if file_path.name in existing and (
                    existing[file_path.name] is None
                    or existing[file_path.name] == file_path.stat().st_size):
                counts["skipped"] += 1
                continue
            try:
                media = MediaFileUpload(str(file_path), resumable=True,
                                        chunksize=8 * 1024 * 1024)
                service.files().create(
                    body={"name": file_path.name, "parents": [drive_cat]},
                    media_body=media, fields="id").execute()
                counts["uploaded"] += 1
                print(f"  uploaded {cat_dir.name}/{file_path.name}")
            except Exception as exc:
                counts["failed"] += 1
                print(f"  FAILED {cat_dir.name}/{file_path.name}: {exc}", file=sys.stderr)
    return counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", default=None, help="Sorted folder to upload")
    parser.add_argument("--auth", action="store_true",
                        help="Run the one-time browser OAuth approval")
    args = parser.parse_args(argv)

    if args.auth:
        get_service()
        print(f"authorized. Token saved to {TOKEN} (keep private).")
        return 0
    if not args.folder:
        parser.error("--folder is required (or use --auth first)")
    folder = Path(args.folder)
    if not folder.is_dir():
        print(f"error: folder not found: {folder}", file=sys.stderr)
        return 2
    counts = upload_folder(folder)
    print(f"\ndone: uploaded={counts['uploaded']} skipped={counts['skipped']} failed={counts['failed']}")
    print(f"Drive: {ROOT_FOLDER_NAME}/<Category>/<filename>")
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
