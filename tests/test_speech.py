import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.speech import transcribe_audio


def test_transcribe_audio_returns_string_for_missing_file():
    result = transcribe_audio("/tmp/does-not-exist.wav")
    assert isinstance(result, str)
    assert result.strip() == ""
