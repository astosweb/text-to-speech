"""Saved speaker-reference voice library stored under samples/voices."""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from voice_platform.config import SAMPLES_DIR

VOICES_DIR = SAMPLES_DIR / "voices"
META_FILE = VOICES_DIR / "voices.json"


def _load_meta() -> list[dict]:
    if not META_FILE.is_file():
        return []
    try:
        return json.loads(META_FILE.read_text())
    except (json.JSONDecodeError, OSError):
        return []


def _save_meta(entries: list[dict]) -> None:
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    META_FILE.write_text(json.dumps(entries, indent=2, ensure_ascii=False))


def list_voices() -> list[dict]:
    voices = []
    for entry in _load_meta():
        if entry.get("file"):
            path = VOICES_DIR / entry["file"]
            if not path.is_file():
                continue
            voices.append({**entry, "url": f"/samples/voices/{entry['file']}"})
        elif entry.get("settings"):
            voices.append(dict(entry))
        else:
            continue
    return sorted(voices, key=lambda v: v.get("created_at", ""), reverse=True)


def save_voice(name: str, source: Path, *, settings: Optional[dict] = None) -> dict:
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    voice_id = uuid.uuid4().hex[:12]
    filename = f"{voice_id}{source.suffix.lower() or '.wav'}"
    shutil.copy2(source, VOICES_DIR / filename)

    entry: dict = {
        "id": voice_id,
        "name": name.strip() or voice_id,
        "file": filename,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if settings:
        if settings.get("voice", {}).get("type") == "custom":
            settings = {**settings, "voice": {"type": "saved", "id": voice_id}}
        entry["settings"] = settings
    _save_meta([*_load_meta(), entry])
    return {**entry, "url": f"/samples/voices/{filename}"}


def save_preset(name: str, settings: dict) -> dict:
    """Save a settings-only preset (no custom audio file)."""
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    voice_id = uuid.uuid4().hex[:12]
    entry = {
        "id": voice_id,
        "name": name.strip() or voice_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "settings": settings,
    }
    _save_meta([*_load_meta(), entry])
    return entry


def delete_voice(voice_id: str) -> bool:
    entries = _load_meta()
    remaining = [e for e in entries if e["id"] != voice_id]
    if len(remaining) == len(entries):
        return False
    for entry in entries:
        if entry["id"] == voice_id and entry.get("file"):
            (VOICES_DIR / entry["file"]).unlink(missing_ok=True)
    _save_meta(remaining)
    return True


def resolve_voice(voice_id: str) -> Path:
    for entry in _load_meta():
        if entry["id"] == voice_id:
            path = VOICES_DIR / entry["file"]
            if path.is_file():
                return path
            raise FileNotFoundError(f"Voice file missing: {path}")
    raise FileNotFoundError(f"Unknown voice: {voice_id}")
