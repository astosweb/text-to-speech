from __future__ import annotations

from pathlib import Path

from voice_platform.config import SAMPLES_DIR

EXAMPLES_DIR = SAMPLES_DIR / "examples"

EXAMPLE_VOICES = [
    {
        "id": "en_coqui",
        "name": "English — Coqui demo",
        "language": "en",
        "file": "examples/en_coqui.wav",
    },
    {
        "id": "en_alt",
        "name": "English — alternate speaker",
        "language": "en",
        "file": "examples/en_alt.wav",
    },
    {
        "id": "tr_coqui",
        "name": "Turkish — Coqui demo",
        "language": "tr",
        "file": "examples/tr_coqui.wav",
    },
]


def list_example_voices() -> list[dict]:
    voices = []
    for voice in EXAMPLE_VOICES:
        path = SAMPLES_DIR / voice["file"]
        if not path.is_file():
            continue
        voices.append(
            {
                **voice,
                "path": str(path),
                "url": f"/samples/{voice['file']}",
            }
        )
    return voices


def resolve_example_voice(voice_id: str) -> Path:
    for voice in EXAMPLE_VOICES:
        if voice["id"] == voice_id:
            path = SAMPLES_DIR / voice["file"]
            if path.is_file():
                return path
            raise FileNotFoundError(f"Example voice file missing: {path}")
    raise FileNotFoundError(f"Unknown example voice: {voice_id}")
