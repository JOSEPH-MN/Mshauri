import os

from dotenv import load_dotenv

load_dotenv()


def _get_provider() -> str:
    provider = (os.getenv("STT_PROVIDER") or "").strip().lower()
    if provider in {"local", "faster-whisper", "whisper-local"}:
        return "local"
    return "local"


# Populated on every transcribe_audio() call so the UI can surface *why* a
# transcription failed (missing key, bad key, network error, ...) instead of
# a generic "no text" message. transcribe_audio() itself still never raises.
_last_error: str = ""


def get_last_transcription_error() -> str:
    """Return the reason the most recent transcribe_audio() call returned "" (if any)."""
    return _last_error


def transcribe_audio(audio_file: str) -> str:
    """Transcribe an audio file using the configured speech backend.

    The function returns a plain transcript string and never raises to the caller.
    If transcription is unavailable, an empty string is returned so the UI can
    show a friendly error message instead of crashing the app. Call
    get_last_transcription_error() afterwards to see why it failed.
    """
    global _last_error
    _last_error = ""

    if not audio_file or not os.path.exists(audio_file):
        _last_error = "No audio file was found to transcribe."
        return ""

    provider = _get_provider()
    try:
        if provider == "local":
            return _transcribe_with_local(audio_file)
    except Exception as exc:
        _last_error = str(exc)
        return ""

    _last_error = f"Unknown STT_PROVIDER: {provider!r}"
    return ""


def _transcribe_with_local(audio_file: str) -> str:
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("faster-whisper is not installed") from exc

    model = WhisperModel("base", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(audio_file, beam_size=5)
    text = " ".join(segment.text for segment in segments)
    return text.strip()