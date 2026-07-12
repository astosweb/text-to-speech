"""Quick-start examples for the voice platform."""

from voice_platform.stt import SpeechToText
from voice_platform.tts import TextToSpeech


def text_to_voice_example():
    tts = TextToSpeech()
    path = tts.synthesize(
        "Hello! This is XTTS version two speaking.",
        "outputs/example_tts.wav",
        language="en",
        speaker_wav="samples/reference.wav",
    )
    print(f"TTS saved to {path}")


def voice_to_text_example():
    stt = SpeechToText()
    result = stt.transcribe("outputs/example_tts.wav")
    print(f"Transcription: {result['text']}")


if __name__ == "__main__":
    text_to_voice_example()
    voice_to_text_example()
