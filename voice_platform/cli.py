from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from voice_platform.config import OUTPUT_DIR, settings
from voice_platform.models_catalog import XTTS_LANGUAGES

app = typer.Typer(
    name="voice",
    help="Text-to-voice (XTTS v2) and voice-to-text (Whisper) platform.",
)
tts_app = typer.Typer(help="Text-to-speech commands.")
stt_app = typer.Typer(help="Speech-to-text commands.")
ft_app = typer.Typer(help="XTTS fine-tuning commands.")
app.add_typer(tts_app, name="tts")
app.add_typer(stt_app, name="stt")
app.add_typer(ft_app, name="finetune")


@tts_app.command("speak")
def tts_speak(
    text: str = typer.Argument(..., help="Text to synthesize."),
    output: Path = typer.Option(
        OUTPUT_DIR / "speech.mp3",
        "--output",
        "-o",
        help="Output audio file path (.mp3 or .wav).",
    ),
    language: str = typer.Option("en", "--language", "-l", help="Target language."),
    speaker: Optional[Path] = typer.Option(
        None,
        "--speaker",
        "-s",
        help="Reference audio for voice cloning (wav/mp3).",
    ),
    finetune_id: Optional[str] = typer.Option(
        None, "--finetune-id", help="Use a fine-tuned model job id."
    ),
    speed: float = typer.Option(1.0, "--speed", min=0.5, max=2.0, help="Speech speed."),
    temperature: Optional[float] = typer.Option(
        None, "--temperature", min=0.05, max=1.5, help="Sampling temperature (expressiveness)."
    ),
):
    """Convert text to speech using XTTS v2."""
    from voice_platform.tts import TextToSpeech

    engine = TextToSpeech(finetune_id=finetune_id)
    path = engine.synthesize(
        text,
        output,
        language=language,
        speaker_wav=speaker,
        speed=speed,
        temperature=temperature,
    )
    typer.echo(f"Saved: {path}")


@tts_app.command("languages")
def tts_languages():
    """List supported XTTS languages."""
    for lang in XTTS_LANGUAGES:
        typer.echo(lang)


@stt_app.command("transcribe")
def stt_transcribe(
    audio: Path = typer.Argument(..., help="Input audio file.", exists=True),
    language: Optional[str] = typer.Option(
        None,
        "--language",
        "-l",
        help="Force language (auto-detect if omitted).",
    ),
    model: Optional[str] = typer.Option(None, "--model", help="Whisper model size."),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Print full JSON result with segments.",
    ),
):
    """Transcribe audio to text using Whisper."""
    from voice_platform.stt import SpeechToText

    engine = SpeechToText(model_size=model)
    result = engine.transcribe(audio, language=language)

    if json_output:
        import json

        typer.echo(json.dumps(result, indent=2))
    else:
        typer.echo(result["text"])
        typer.echo(
            f"\n[lang={result['language']}, "
            f"prob={result['language_probability']:.2f}, "
            f"duration={result['duration']:.1f}s]",
            err=True,
        )


@ft_app.command("prepare")
def finetune_prepare(
    audio_dir: Path = typer.Argument(..., help="Directory with wav/mp3/flac files.", exists=True),
    output: Path = typer.Option(
        Path("models/finetune/dataset"),
        "--output",
        "-o",
        help="Dataset output directory.",
    ),
    language: str = typer.Option("en", "--language", "-l"),
    whisper_model: Optional[str] = typer.Option(None, "--whisper", help="Whisper model for transcription."),
):
    """Prepare an XTTS fine-tuning dataset from audio files."""
    from voice_platform.dataset import _list_audios, prepare_dataset

    files = _list_audios(audio_dir)
    if not files:
        raise typer.Exit("No audio files found")

    train_csv, eval_csv, total = prepare_dataset(
        files,
        language=language,
        out_path=output,
        whisper_model=whisper_model or settings.finetune_whisper_model,
    )
    typer.echo(f"Dataset ready ({total:.1f}s audio)")
    typer.echo(f"Train: {train_csv}")
    typer.echo(f"Eval:  {eval_csv}")


@ft_app.command("retranscribe")
def finetune_retranscribe(
    dataset_dir: Path = typer.Argument(..., help="Dataset directory with wavs/ and metadata CSVs.", exists=True),
    language: str = typer.Option("en", "--language", "-l"),
    whisper_model: Optional[str] = typer.Option(None, "--whisper", help="Whisper model for transcription."),
):
    """Re-transcribe existing dataset clips with accurate per-clip text."""
    from voice_platform.dataset import retranscribe_dataset

    train_csv, eval_csv = retranscribe_dataset(
        dataset_dir,
        language=language,
        whisper_model=whisper_model,
    )
    typer.echo(f"Updated train: {train_csv}")
    typer.echo(f"Updated eval:  {eval_csv}")


@ft_app.command("train")
def finetune_train(
    train_csv: Path = typer.Argument(..., help="metadata_train.csv", exists=True),
    eval_csv: Path = typer.Argument(..., help="metadata_eval.csv", exists=True),
    name: str = typer.Option("my-voice", "--name", "-n"),
    language: str = typer.Option("en", "--language", "-l"),
    epochs: int = typer.Option(10, "--epochs", "-e"),
    batch_size: int = typer.Option(2, "--batch-size", "-b"),
    grad_accum: int = typer.Option(4, "--grad-accum"),
):
    """Start XTTS GPT encoder fine-tuning (runs in foreground)."""
    from voice_platform.finetune import JobStatus, create_job, run_training_blocking

    job = create_job(name, language, epochs=epochs, batch_size=batch_size, grad_accum=grad_accum)
    typer.echo(f"Job id: {job.id}")
    typer.echo("Training… (this takes a while)")

    final = run_training_blocking(job, train_csv, eval_csv)
    if final.status == JobStatus.FAILED:
        raise typer.Exit(final.message)
    typer.echo(f"Done: {final.checkpoint_path}")


@ft_app.command("list")
def finetune_list():
    """List fine-tuning jobs and completed models."""
    from voice_platform.finetune import list_jobs

    for job in list_jobs():
        typer.echo(f"{job.id}  [{job.status.value}]  {job.name}  ({job.language})")
        if job.checkpoint_path:
            typer.echo(f"  checkpoint: {job.checkpoint_path}")


@app.command("info")
def info():
    """Show platform configuration."""
    typer.echo(f"XTTS model:  {settings.xtts_model}")
    typer.echo(f"Whisper:     {settings.whisper_model}")
    typer.echo(f"Output dir:  {settings.output_dir}")
    typer.echo(f"Samples dir: {settings.samples_dir}")
    typer.echo(f"Languages:   {', '.join(XTTS_LANGUAGES)}")


def main():
    app()


if __name__ == "__main__":
    main()
