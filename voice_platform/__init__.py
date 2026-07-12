"""Text-to-voice and voice-to-text platform using XTTS v2 and Whisper."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from voice_platform.stt import SpeechToText
    from voice_platform.tts import TextToSpeech

__all__ = ["TextToSpeech", "SpeechToText"]


def __getattr__(name: str):
    if name == "TextToSpeech":
        from voice_platform.tts import TextToSpeech

        return TextToSpeech
    if name == "SpeechToText":
        from voice_platform.stt import SpeechToText

        return SpeechToText
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
