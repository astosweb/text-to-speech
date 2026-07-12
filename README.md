# Voice Studio

Local text-to-speech and speech-to-text platform for Python, with a bilingual (English/Turkish) web interface.

| Feature | Engine | Notes |
|---------|--------|-------|
| **Text → Voice** | [XTTS v2](https://huggingface.co/coqui/XTTS-v2) | Multilingual, optional voice cloning from a short reference clip |
| **Voice → Text** | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Fast local transcription with auto language detection |

Web UI highlights:

- English / Turkish interface toggle (remembered across sessions)
- Voice library: record or upload a reference voice once, save it, reuse it
- Speed and expressiveness (temperature) controls for TTS
- MP3 / WAV output, drag & drop uploads, transcript timestamps + copy/download
- Live engine status (device, model loaded) in the header

## Requirements

- Python **3.9+** (3.10+ recommended; coqui-tts supports up to 3.14)
- **espeak-ng** (required by Coqui TTS for phonemes): `brew install espeak-ng`
- ~4 GB RAM minimum (8 GB+ recommended)
- Optional: NVIDIA GPU or Apple Silicon for faster inference
- With **PyTorch 2.9+**, `torchcodec` is required for Coqui audio I/O (included via `coqui-tts[codec]` in `requirements.txt`)

## Setup

```bash
cd voice2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy env defaults if needed:

```bash
cp .env.example .env
```

The `.env` includes `COQUI_TOS_AGREED=1` to accept the [Coqui CPML license](https://coqui.ai/cpml) (non-commercial use). Without it, XTTS prompts interactively on first run.

On first run, XTTS v2 and Whisper models download automatically (~2 GB for XTTS).

**Important:** XTTS v2 requires a short reference voice clip. Add a ~6 second WAV file at `samples/reference.wav` before running TTS.

## CLI

```bash
# Text to speech (default English)
python -m voice_platform.cli tts speak "Hello, this is XTTS v2."

# Turkish, slightly faster and calmer delivery
python -m voice_platform.cli tts speak "Merhaba dünya." -l tr --speed 1.1 --temperature 0.6

# With voice cloning — place a ~6s reference WAV in samples/
python -m voice_platform.cli tts speak "Cloned voice test." \
  --speaker samples/reference.wav \
  --language en \
  --output outputs/cloned.wav

# List supported TTS languages
python -m voice_platform.cli tts languages

# Speech to text
python -m voice_platform.cli stt transcribe path/to/audio.wav

# Full JSON with timestamps
python -m voice_platform.cli stt transcribe path/to/audio.wav --json
```

After `pip install -e .` you can also use the `voice` command:

```bash
voice tts speak "Hello world"
voice stt transcribe recording.wav
```

## Web UI & REST API

Start the server:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open http://localhost:8000 for the web UI, or http://localhost:8000/docs for Swagger API docs.

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/ready` | Engine/device status |
| `GET` | `/languages` | XTTS supported languages |
| `POST` | `/tts` | JSON body → synthesize speech (`speed`, `temperature` optional) |
| `GET` | `/tts/{filename}` | Download generated audio |
| `POST` | `/stt` | Upload audio → transcription |
| `POST` | `/tts/upload` | TTS with uploaded/saved speaker reference |
| `GET` | `/voices` | List saved reference voices |
| `POST` | `/voices` | Save a reference voice (`name` + `file`) |
| `DELETE` | `/voices/{id}` | Delete a saved voice |

**TTS example:**

```bash
curl -X POST http://localhost:8000/tts \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello from the API.", "language": "en", "speed": 1.1, "temperature": 0.7}'
```

**STT example:**

```bash
curl -X POST http://localhost:8000/stt \
  -F "file=@recording.wav"
```

**TTS with voice clone:**

```bash
curl -X POST http://localhost:8000/tts/upload \
  -F "text=This is my cloned voice." \
  -F "language=en" \
  -F "speaker=@samples/reference.wav" \
  -o outputs/api_clone.wav
```

## Python API

```python
from voice_platform import TextToSpeech, SpeechToText

# Text → voice
tts = TextToSpeech()
tts.synthesize(
    "Merhaba dünya!",
    "outputs/merhaba.wav",
    language="tr",
    speaker_wav="samples/reference.wav",  # optional
)

# Voice → text
stt = SpeechToText(model_size="base")
result = stt.transcribe("recording.wav")
print(result["text"])
```

## Fine-tuning (XTTS v2)

Fine-tune the XTTS GPT encoder on your own voice. You need **at least ~2 minutes** of clean speech (wav/mp3/flac).

### Web UI

Open the **Fine-tune** tab → upload audio → start training. When complete, pick the model in the TTS **Fine-tuned model** dropdown.

### CLI

```bash
# 1. Prepare dataset (transcribes & slices audio with Whisper)
python -m voice_platform.cli finetune prepare ./my_recordings -o models/finetune/dataset -l en

# 2. Train (downloads base XTTS weights on first run)
python -m voice_platform.cli finetune train models/finetune/dataset/metadata_train.csv \
  models/finetune/dataset/metadata_eval.csv --name my-voice -l en

# 3. List jobs / checkpoints
python -m voice_platform.cli finetune list

# 4. Use fine-tuned model for TTS
python -m voice_platform.cli tts speak "Hello from my voice." --finetune-id <job_id> -o outputs/out.wav
```

Checkpoints are saved under `models/finetune/<job_id>/`.

For better dataset transcripts during prep, set `WHISPER_MODEL=medium` or `large-v2` in `.env`.

## Project layout

```
voice2/
├── app/main.py           # FastAPI server
├── voice_platform/
│   ├── tts.py            # XTTS v2 wrapper
│   ├── stt.py            # Whisper wrapper
│   ├── finetune.py       # XTTS fine-tuning jobs
│   ├── dataset.py        # Dataset preparation
│   ├── cli.py            # Typer CLI
│   └── config.py         # Settings
├── models/finetune/      # Fine-tuned checkpoints
├── outputs/              # Generated audio
├── samples/              # Reference speaker clips
└── requirements.txt
```

## Supported TTS languages

`en`, `es`, `fr`, `de`, `it`, `pt`, `pl`, `tr`, `ru`, `nl`, `cs`, `ar`, `zh-cn`, `ja`, `hu`, `ko`, `hi`

## Tips

- **Voice cloning**: Use a clean 6–20 second WAV of the target speaker. Put it in `samples/`.
- **Whisper model size**: Set `WHISPER_MODEL=small` or `medium` in `.env` for better accuracy (slower).
- **GPU**: Set `DEVICE=cuda` (NVIDIA) or leave unset for auto-detection (includes Apple MPS for XTTS).
