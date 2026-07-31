import os

from dotenv import load_dotenv

load_dotenv()


def _get_provider() -> str:
    provider = (os.getenv("STT_PROVIDER") or "").strip().lower()
    if provider in {"xai", "x-ai", "xai-stt"}:
        return "xai"
    if provider in {"local", "faster-whisper", "whisper-local"}:
        return "local"
    return "xai"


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
        if provider == "xai":
            return _transcribe_with_xai(audio_file)
        if provider == "local":
            return _transcribe_with_local(audio_file)
    except Exception as exc:
        _last_error = str(exc)
        return ""

    _last_error = f"Unknown STT_PROVIDER: {provider!r}"
    return ""


def _transcribe_with_xai(audio_file: str) -> str:
    """Transcribe audio using xAI's Speech to Text API.

    This is a dedicated REST endpoint (POST https://api.x.ai/v1/stt), NOT the
    OpenAI-compatible /v1/audio/transcriptions path — xAI does not implement
    that route, and it does not serve models named "grok-4o-mini-transcribe",
    "whisper-1", or "whisper-large-v3". Its one STT model is "grok-stt" and
    the request/response shape is its own (see docs.x.ai/developers/
    model-capabilities/audio/speech-to-text). We therefore call it directly
    with `requests` instead of going through the openai SDK client.
    """
    api_key = os.getenv("XAI_API_KEY") or ""
    if not api_key:
        raise RuntimeError("XAI_API_KEY is not configured")

    try:
        import requests
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("requests package is not installed") from exc

    url = "https://api.x.ai/v1/stt"
    headers = {"Authorization": f"Bearer {api_key}"}

    try:
        with open(audio_file, "rb") as handle:
            # `file` must be the LAST field in the multipart body per xAI's docs,
            # so it's passed as its own `files=` argument after `data=`.
            response = requests.post(
                url,
                headers=headers,
                data=[("format", "true"), ("language", "en")],
                files={"file": (os.path.basename(audio_file), handle, "audio/wav")},
                timeout=60,
            )
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"xAI STT request failed: {exc}") from exc

    if response.status_code == 401:
        raise RuntimeError("xAI STT rejected the request: XAI_API_KEY is invalid or expired.")
    if response.status_code != 200:
        raise RuntimeError(f"xAI STT error {response.status_code}: {response.text[:300]}")

    payload = response.json()
    text = str(payload.get("text", "") or "").strip()
    if not text:
        raise RuntimeError("xAI transcription returned no text")
    return text


def _transcribe_with_local(audio_file: str) -> str:
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("faster-whisper is not installed") from exc

    model = WhisperModel("base", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(audio_file, beam_size=5)
    text = " ".join(segment.text for segment in segments)
    return text.strip()