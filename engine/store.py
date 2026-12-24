"""Durable storage for things that must survive Streamlit Cloud reboots and redeploys (tracked picks, results,
bankroll challenges): JSON files kept in the app's own GitHub repo on a separate data branch, through the GitHub
Contents API.

Configure with Streamlit secrets (or environment variables):
    GITHUB_TOKEN   a fine-grained token with "Contents: read and write" on this repository
    GITHUB_REPO    owner/name (default: thomps2205/Nba-predictor-)
    DATA_BRANCH    branch the data lives on (default: sharpboard-data; created on first save from the default
                   branch). A separate branch, so saving a pick never triggers an app redeploy.
Without a token everything falls back to the local cache folder (fine for running on your own computer).
"""

from __future__ import annotations

import base64
import json
import os
import threading
import time

import requests

API = "https://api.github.com"
DEFAULT_REPO = "thomps2205/Nba-predictor-"
DEFAULT_BRANCH = "sharpboard-data"
READ_TTL = 30  # seconds a fetched file is reused before asking GitHub again

_lock = threading.Lock()
_cache: dict[str, tuple[float, object, str | None]] = {}  # path -> (fetched at, data, sha)
LAST_ERROR: dict[str, str] = {}


def _secret(name: str, default: str = "") -> str:
    v = os.environ.get(name)
    if v:
        return v
    try:
        import streamlit as st

        return str(st.secrets.get(name, default) or default)
    except Exception:
        return default


def config() -> dict:
    return {"token": _secret("GITHUB_TOKEN"), "repo": _secret("GITHUB_REPO", DEFAULT_REPO),
            "branch": _secret("DATA_BRANCH", DEFAULT_BRANCH)}


def enabled() -> bool:
    return bool(config()["token"])


def _headers(tok: str) -> dict:
    return {"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "sharpboard-app"}


def _ensure_branch(cfg: dict) -> None:
    h = _headers(cfg["token"])
    r = requests.get(f"{API}/repos/{cfg['repo']}/git/ref/heads/{cfg['branch']}", headers=h, timeout=10)
    if r.status_code == 200:
        return
    repo = requests.get(f"{API}/repos/{cfg['repo']}", headers=h, timeout=10)
    repo.raise_for_status()
    base = repo.json().get("default_branch", "main")
    ref = requests.get(f"{API}/repos/{cfg['repo']}/git/ref/heads/{base}", headers=h, timeout=10)
    ref.raise_for_status()
    sha = ref.json()["object"]["sha"]
    c = requests.post(f"{API}/repos/{cfg['repo']}/git/refs", headers=h, timeout=10,
                      json={"ref": f"refs/heads/{cfg['branch']}", "sha": sha})
    if c.status_code not in (201, 422):  # 422 = created meanwhile
        c.raise_for_status()


def _get(cfg: dict, path: str):
    r = requests.get(f"{API}/repos/{cfg['repo']}/contents/{path}", headers=_headers(cfg["token"]),
                     params={"ref": cfg["branch"]}, timeout=10)
    if r.status_code == 404:
        return None, None
    r.raise_for_status()
    d = r.json()
    raw = base64.b64decode(d.get("content", "")).decode("utf-8") if d.get("content") else ""
    if not raw and d.get("download_url"):  # files over 1 MB come without inline content
        raw = requests.get(d["download_url"], headers=_headers(cfg["token"]), timeout=15).text
    return (json.loads(raw) if raw.strip() else None), d.get("sha")


def read(path: str, default=None):
    """The JSON stored at `path` on the data branch (cached briefly); `default` if missing or unreachable."""
    cfg = config()
    if not cfg["token"]:
        return default
    with _lock:
        hit = _cache.get(path)
        if hit and time.time() - hit[0] < READ_TTL:
            return hit[1] if hit[1] is not None else default
    try:
        data, sha = _get(cfg, path)
    except Exception as e:
        LAST_ERROR[path] = f"{type(e).__name__}: {e}"
        return default
    with _lock:
        _cache[path] = (time.time(), data, sha)
    return data if data is not None else default


def write(path: str, data, message: str, merge=None) -> bool:
    """Save JSON to `path` on the data branch. `merge(remote, mine)` combines with a newer remote copy when
    someone (another device, the cron job) saved in between. Returns True on success."""
    cfg = config()
    if not cfg["token"]:
        return False
    body = data
    for attempt in range(3):
        try:
            remote, sha = _get(cfg, path)
            if remote is not None and merge is not None:
                body = merge(remote, data)
            payload = {"message": message, "branch": cfg["branch"],
                       "content": base64.b64encode(json.dumps(body, indent=1).encode()).decode()}
            if sha:
                payload["sha"] = sha
            r = requests.put(f"{API}/repos/{cfg['repo']}/contents/{path}", headers=_headers(cfg["token"]),
                             json=payload, timeout=15)
            if r.status_code == 404 and attempt == 0:  # branch doesn't exist yet
                _ensure_branch(cfg)
                continue
            if r.status_code in (409, 422) and attempt < 2:  # someone saved in between: refetch + merge
                continue
            r.raise_for_status()
            with _lock:
                _cache[path] = (time.time(), body, r.json().get("content", {}).get("sha"))
            LAST_ERROR.pop(path, None)
            return True
        except Exception as e:
            LAST_ERROR[path] = f"{type(e).__name__}: {e}"
            if attempt == 2:
                return False
    return False


def status() -> str:
    cfg = config()
    if not cfg["token"]:
        return "local only (add GITHUB_TOKEN in Streamlit secrets to keep data across reboots)"
    err = next(iter(LAST_ERROR.values()), "")
    return f"GitHub · {cfg['repo']}@{cfg['branch']}" + (f" · last error: {err[:80]}" if err else "")
