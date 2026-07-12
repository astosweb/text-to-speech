from __future__ import annotations

import shutil
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from voice_platform.audio import mime_type
from voice_platform.config import OUTPUT_DIR, SAMPLES_DIR, settings
from voice_platform.models_catalog import XTTS_LANGUAGES, XTTS_MODEL_ID
from voice_platform.device import device_info

STATIC_DIR = Path(__file__).resolve().parent / "static"

_tts_cache: dict = {}
_tts_lock = threading.Lock()
_tts_preload_error: str | None = None
_stt = None


def get_tts(finetune_id: Optional[str] = None):
    key = f"finetune:{finetune_id}" if finetune_id else XTTS_MODEL_ID

    if key in _tts_cache:
        return _tts_cache[key]

    with _tts_lock:
        if key not in _tts_cache:
            from voice_platform.tts import TextToSpeech

            _tts_cache[key] = TextToSpeech(finetune_id=finetune_id)
    return _tts_cache[key]


def _preload_tts() -> None:
    global _tts_preload_error
    try:
        device = device_info()["device"]
        print(f"Preloading XTTS v2 on {device}…")
        get_tts().warmup()
        _tts_preload_error = None
        print("TTS ready.")
    except Exception as exc:
        _tts_preload_error = str(exc)
        print(f"TTS preload failed: {exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.preload_tts:
        threading.Thread(target=_preload_tts, daemon=True).start()
    yield


app = FastAPI(
    title="Voice Studio",
    description="Local text-to-speech (XTTS v2) and speech-to-text (Whisper) platform",
    version="2.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")


def get_stt():
    global _stt
    if _stt is None:
        from voice_platform.stt import SpeechToText

        _stt = SpeechToText()
    return _stt


def _form_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    language: str = "en"
    format: Optional[str] = Field(None, description="Output format: mp3 or wav")
    finetune_id: Optional[str] = Field(None, description="Fine-tuned model job id")
    speaker_wav: Optional[str] = Field(
        None,
        description="Path to reference audio on server for voice cloning",
    )
    speed: Optional[float] = Field(None, ge=0.5, le=2.0, description="Speech speed")
    pitch: Optional[float] = Field(
        None, ge=-12.0, le=12.0, description="Pitch shift in semitones (negative = deeper)"
    )
    volume: Optional[float] = Field(None, ge=0.25, le=2.0, description="Output volume multiplier")
    split_sentences: Optional[bool] = Field(None, description="Split text into sentences for synthesis")
    sentence_pause_ms: Optional[int] = Field(
        None, ge=0, le=2000, description="Pause between sentences in milliseconds"
    )
    trim_silence: Optional[bool] = Field(None, description="Trim leading/trailing silence")
    normalize: Optional[bool] = Field(None, description="Peak-normalize output audio")
    fade_ms: Optional[int] = Field(None, ge=0, le=500, description="Fade in/out duration in ms")
    denoise: Optional[bool] = Field(None, description="Reduce background noise in output")
    mp3_bitrate: Optional[int] = Field(None, ge=64, le=320, description="MP3 export bitrate")
    temperature: Optional[float] = Field(None, ge=0.05, le=1.5)
    top_p: Optional[float] = Field(None, ge=0.05, le=1.0, description="Nucleus sampling")
    repetition_penalty: Optional[float] = Field(None, ge=1.0, le=20.0)
    top_k: Optional[int] = Field(None, ge=0, le=100)
    length_penalty: Optional[float] = Field(None, ge=0.5, le=2.0)


class TTSResponse(BaseModel):
    file: str
    language: str


class STTResponse(BaseModel):
    text: str
    language: str
    language_probability: float
    duration: float
    segments: list[dict]


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    espeak_ok = False
    try:
        from voice_platform.transformers_compat import apply_transformers_compat

        apply_transformers_compat()
        from TTS.tts.utils.text.phonemizers.espeak_wrapper import ESpeak

        espeak_ok = ESpeak.is_available()
    except Exception:
        pass

    info = device_info(settings.device)
    tts_loaded = XTTS_MODEL_ID in _tts_cache
    return {
        **info,
        "tts_loaded": tts_loaded,
        "model": XTTS_MODEL_ID,
        "espeak": espeak_ok,
        "preload_error": None if tts_loaded else _tts_preload_error,
    }


@app.get("/tts/models")
def tts_models():
    from voice_platform.models_catalog import list_tts_models

    return {"models": list_tts_models()}


@app.get("/languages")
def languages():
    from voice_platform.models_catalog import XTTS_SPEC

    return {"languages": list(XTTS_SPEC.languages), "model": XTTS_SPEC.id}


@app.get("/examples/voices")
def example_voices():
    from voice_platform.examples import list_example_voices

    return {"voices": list_example_voices()}


@app.post("/tts", response_model=TTSResponse)
def text_to_speech(body: TTSRequest):
    speaker_path = None
    if body.speaker_wav:
        speaker_path = Path(body.speaker_wav)
        if not speaker_path.is_file():
            raise HTTPException(404, f"Speaker file not found: {body.speaker_wav}")

    fmt = (body.format or settings.audio_format).lstrip(".")
    filename = f"{uuid.uuid4().hex}.{fmt}"
    output = OUTPUT_DIR / filename

    try:
        get_tts(body.finetune_id).synthesize(
            body.text,
            output,
            language=body.language,
            speaker_wav=speaker_path,
            speed=body.speed,
            pitch=body.pitch,
            volume=body.volume,
            split_sentences=body.split_sentences if body.split_sentences is not None else True,
            sentence_pause_ms=body.sentence_pause_ms,
            trim_silence=bool(body.trim_silence),
            normalize=bool(body.normalize),
            fade_ms=body.fade_ms,
            denoise=bool(body.denoise),
            mp3_bitrate=body.mp3_bitrate,
            temperature=body.temperature,
            top_p=body.top_p,
            repetition_penalty=body.repetition_penalty,
            top_k=body.top_k,
            length_penalty=body.length_penalty,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return TTSResponse(file=output.name, language=body.language)


@app.get("/tts/{filename}")
def download_tts(filename: str):
    path = OUTPUT_DIR / filename
    if not path.is_file():
        raise HTTPException(404, "Audio file not found")
    return FileResponse(path, media_type=mime_type(path), filename=filename)


@app.post("/convert/mp3-to-wav")
async def convert_mp3_to_wav(
    file: UploadFile = File(...),
    sample_rate: Optional[int] = Form(None),
):
    if not file.filename:
        raise HTTPException(400, "No file uploaded")

    suffix = Path(file.filename).suffix.lower()
    if suffix != ".mp3":
        raise HTTPException(400, "Only MP3 files are supported")

    temp_mp3 = OUTPUT_DIR / f"upload_{uuid.uuid4().hex}.mp3"
    wav_path = OUTPUT_DIR / f"{uuid.uuid4().hex}.wav"

    try:
        with temp_mp3.open("wb") as f:
            shutil.copyfileobj(file.file, f)

        from voice_platform.audio import mp3_to_wav

        mp3_to_wav(temp_mp3, wav_path, sample_rate=sample_rate)
        stem = Path(file.filename).stem or "converted"
        return FileResponse(
            wav_path,
            media_type=mime_type(wav_path),
            filename=f"{stem}.wav",
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        temp_mp3.unlink(missing_ok=True)


@app.post("/stt", response_model=STTResponse)
async def speech_to_text(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    denoise: Optional[str] = Form(None),
):
    if not file.filename:
        raise HTTPException(400, "No file uploaded")

    suffix = Path(file.filename).suffix or f".{settings.audio_format}"
    temp_path = OUTPUT_DIR / f"upload_{uuid.uuid4().hex}{suffix}"

    try:
        with temp_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)

        if _form_bool(denoise):
            from voice_platform.audio import denoise_file

            temp_path = denoise_file(temp_path)

        result = get_stt().transcribe(temp_path, language=language)
        return STTResponse(**result)
    finally:
        temp_path.unlink(missing_ok=True)


@app.get("/finetune/models")
def finetune_models():
    from voice_platform.finetune import list_models

    return {"models": list_models()}


@app.get("/finetune/jobs")
def finetune_jobs():
    from voice_platform.finetune import list_jobs

    return {"jobs": [job.to_dict() for job in list_jobs()]}


@app.get("/finetune/jobs/{job_id}")
def finetune_job_status(job_id: str):
    from voice_platform.finetune import get_job

    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job.to_dict()


@app.post("/finetune/jobs")
async def finetune_start(
    name: str = Form(...),
    language: str = Form("en"),
    epochs: int = Form(10),
    batch_size: int = Form(2),
    grad_accum: int = Form(4),
    files: list[UploadFile] = File(...),
):
    if language not in XTTS_LANGUAGES:
        raise HTTPException(400, f"Unsupported language: {language}")
    if not files:
        raise HTTPException(400, "Upload at least one audio file")

    from voice_platform.finetune import create_job, start_job

    job = create_job(
        name,
        language,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
    )
    input_dir = OUTPUT_DIR / f"finetune_input_{job.id}"
    input_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    for upload in files:
        if not upload.filename:
            continue
        dest = input_dir / Path(upload.filename).name
        with dest.open("wb") as f:
            shutil.copyfileobj(upload.file, f)
        saved.append(dest)

    if not saved:
        raise HTTPException(400, "No valid audio files uploaded")

    start_job(job, saved)
    return job.to_dict()


@app.post("/tts/upload")
async def text_to_speech_with_speaker(
    text: str = Form(...),
    language: str = Form("en"),
    format: Optional[str] = Form(None),
    finetune_id: Optional[str] = Form(None),
    example_voice: Optional[str] = Form(None),
    saved_voice: Optional[str] = Form(None),
    speed: Optional[float] = Form(None),
    pitch: Optional[float] = Form(None),
    volume: Optional[float] = Form(None),
    split_sentences: Optional[str] = Form(None),
    sentence_pause_ms: Optional[int] = Form(None),
    trim_silence: Optional[str] = Form(None),
    normalize: Optional[str] = Form(None),
    fade_ms: Optional[int] = Form(None),
    denoise: Optional[str] = Form(None),
    denoise_speaker: Optional[str] = Form(None),
    mp3_bitrate: Optional[int] = Form(None),
    temperature: Optional[float] = Form(None),
    top_p: Optional[float] = Form(None),
    repetition_penalty: Optional[float] = Form(None),
    top_k: Optional[int] = Form(None),
    length_penalty: Optional[float] = Form(None),
    save_voice_as: Optional[str] = Form(None),
    speaker: Optional[UploadFile] = File(None),
):
    speaker_path: Path | None = None
    temp_speaker = False
    fmt = (format or settings.audio_format).lstrip(".")
    output = OUTPUT_DIR / f"{uuid.uuid4().hex}.{fmt}"

    try:
        if speaker and speaker.filename:
            speaker_suffix = Path(speaker.filename).suffix or ".wav"
            speaker_path = OUTPUT_DIR / f"speaker_{uuid.uuid4().hex}{speaker_suffix}"
            temp_speaker = True
            with speaker_path.open("wb") as f:
                shutil.copyfileobj(speaker.file, f)
            if _form_bool(denoise_speaker):
                from voice_platform.audio import denoise_file

                speaker_path = denoise_file(speaker_path)
            if save_voice_as:
                from voice_platform.voices import save_voice

                save_voice(save_voice_as, speaker_path)
        elif saved_voice:
            from voice_platform.voices import resolve_voice

            speaker_path = resolve_voice(saved_voice)
        elif example_voice:
            from voice_platform.examples import resolve_example_voice

            speaker_path = resolve_example_voice(example_voice)

        result = get_tts(finetune_id).synthesize(
            text,
            output,
            language=language,
            speaker_wav=speaker_path,
            speed=speed,
            pitch=pitch,
            volume=volume,
            split_sentences=_form_bool(split_sentences, default=True),
            sentence_pause_ms=sentence_pause_ms,
            trim_silence=_form_bool(trim_silence),
            normalize=_form_bool(normalize),
            fade_ms=fade_ms,
            denoise=_form_bool(denoise),
            mp3_bitrate=mp3_bitrate,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            top_k=top_k,
            length_penalty=length_penalty,
        )
        return FileResponse(result, media_type=mime_type(result), filename=result.name)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        if temp_speaker and speaker_path:
            speaker_path.unlink(missing_ok=True)


@app.get("/voices")
def saved_voices():
    from voice_platform.voices import list_voices

    return {"voices": list_voices()}


@app.post("/voices")
async def create_saved_voice(
    name: str = Form(...),
    file: Optional[UploadFile] = File(None),
    settings: Optional[str] = Form(None),
):
    import json

    from voice_platform.voices import save_preset, save_voice

    parsed_settings = None
    if settings:
        try:
            parsed_settings = json.loads(settings)
        except json.JSONDecodeError as exc:
            raise HTTPException(400, "Invalid settings JSON") from exc

    if file and file.filename:
        suffix = Path(file.filename).suffix or ".wav"
        temp_path = OUTPUT_DIR / f"voice_{uuid.uuid4().hex}{suffix}"
        try:
            with temp_path.open("wb") as f:
                shutil.copyfileobj(file.file, f)
            return save_voice(name, temp_path, settings=parsed_settings)
        finally:
            temp_path.unlink(missing_ok=True)

    if parsed_settings:
        return save_preset(name, parsed_settings)

    raise HTTPException(400, "Upload audio or provide settings for a preset")


@app.delete("/voices/{voice_id}")
def remove_saved_voice(voice_id: str):
    from voice_platform.voices import delete_voice

    if not delete_voice(voice_id):
        raise HTTPException(404, "Voice not found")
    return {"deleted": voice_id}
