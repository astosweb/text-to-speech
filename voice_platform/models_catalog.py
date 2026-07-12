from __future__ import annotations

from dataclasses import dataclass

XTTS_MODEL_ID = "xtts_v2"
XTTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

XTTS_LANGUAGES = (
    "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl",
    "cs", "ar", "zh-cn", "ja", "hu", "ko", "hi",
)


@dataclass(frozen=True)
class TTSModelSpec:
    id: str
    name: str
    model_name: str
    languages: tuple[str, ...]
    description: str
    default_language: str = "en"

    @property
    def needs_reference(self) -> bool:
        return True

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "model_name": self.model_name,
            "languages": list(self.languages),
            "description": self.description,
            "default_language": self.default_language,
            "needs_reference": self.needs_reference,
        }


XTTS_SPEC = TTSModelSpec(
    id=XTTS_MODEL_ID,
    name="XTTS v2",
    model_name=XTTS_MODEL_NAME,
    languages=tuple(XTTS_LANGUAGES),
    description="Multilingual voice cloning (17 languages).",
    default_language="en",
)


def list_tts_models() -> list[dict]:
    return [XTTS_SPEC.to_dict()]


def get_model_spec(model_id: str | None = None) -> TTSModelSpec:
    if model_id and model_id != XTTS_MODEL_ID:
        raise ValueError(f"Unknown TTS model: {model_id}. Only XTTS v2 is supported.")
    return XTTS_SPEC
