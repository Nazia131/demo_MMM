"""Regression tests for ``encoders.audio_encoder``.

Whisper and the text model are replaced by small fakes, so nothing here needs
torch or a model download.  The acoustic tests use short synthetic tones and
need librosa + soundfile (skipped when they are missing).
"""
import numpy as np
import pytest

from encoders.audio_encoder import AudioEncoder
from utils.config import get_coefficient

librosa = pytest.importorskip("librosa")
sf = pytest.importorskip("soundfile")

W_T = get_coefficient("audio_transcript_weight")
W_A = get_coefficient("audio_acoustic_weight")
MIN_AUDIO = get_coefficient("cross_modal_min_audio_score")


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------

class _FakeText:
    """Flags any text containing a trigger phrase."""

    def __init__(self, triggers=("kill you",)):
        self.triggers = triggers

    def encode(self, text):
        harmful = any(t in text.lower() for t in self.triggers)
        elements = [{"id": "text_0", "label": "text", "type": "text",
                     "harmful_signal": False, "full_label": text}]
        if harmful:
            elements.append({"id": "text_1", "label": "threat", "type": "text",
                             "harmful_signal": True, "full_label": "threat"})
        return {"elements": elements, "harm_score": 0.9 if harmful else 0.05,
                "modality": "text"}


class _FakeWhisper:
    def __init__(self, segments, language="en"):
        self.segments = segments
        self.language = language
        self.kwargs = None

    def transcribe(self, _audio, **kwargs):
        self.kwargs = kwargs
        text = " ".join(s["text"].strip() for s in self.segments)
        return {"text": text, "language": self.language, "segments": self.segments}


def _encoder(segments, language="en", forced_language=None, triggers=("kill you",)):
    """An AudioEncoder built without loading Whisper."""
    enc = object.__new__(AudioEncoder)
    enc.device = "cpu"
    enc._config_path = None
    enc._language = forced_language
    enc._whisper = _FakeWhisper(segments, language)
    enc._text_encoder = _FakeText(triggers)
    enc._w_transcript = W_T
    enc._w_acoustic = W_A
    enc._agitation_sigma_ratio = get_coefficient("acoustic_agitation_sigma_ratio")
    enc._pitch_fmin = get_coefficient("acoustic_pitch_fmin_hz")
    enc._pitch_fmax = get_coefficient("acoustic_pitch_fmax_hz")
    return enc


def _tone(path, sr=16000, seconds=1.0, f0=180.0, vibrato_hz=0.0, vibrato_depth=0.0):
    t = np.arange(int(sr * seconds)) / sr
    phase = 2 * np.pi * f0 * t
    if vibrato_depth:
        phase = phase + vibrato_depth * np.sin(2 * np.pi * vibrato_hz * t)
    y = 0.3 * np.sin(phase) + 0.1 * np.sin(2 * phase)
    sf.write(str(path), y.astype("float32"), sr)
    return str(path)


def _agitated(enc, flag=True):
    """Force the acoustic stage to report (or not report) agitation."""
    def fake(_path, samples=None):
        return {"rms_energy": 0.1, "spectral_centroid": 2000.0, "pitch_mean": 200.0,
                "pitch_std": 200.0 if flag else 5.0, "pitch_cov": 1.0 if flag else 0.02,
                "zero_crossing_rate": 0.1, "tempo": 120.0, "duration": 1.0,
                "agitation": 1.0 if flag else 0.02, "agitated": flag}
    enc._extract_acoustic_features = fake


# --------------------------------------------------------------------------
# Score blend
# --------------------------------------------------------------------------

def test_agitated_voice_with_harmless_transcript_stays_harmless(tmp_path):
    enc = _encoder([{"start": 0.0, "end": 2.0, "text": "see you at lunch"}])
    _agitated(enc)
    out = enc.encode(_tone(tmp_path / "a.wav"))
    # Old blend gave 0.7*0.05 + 0.3*1.0 = 0.335, above the audio cut-off.
    assert out["harm_score"] < MIN_AUDIO
    assert out["harm_score"] == pytest.approx(0.05 * (1 + W_A / W_T))
    assert not out["elements"][0]["harmful_signal"]


def test_agitation_amplifies_a_toxic_transcript(tmp_path):
    seg = [{"start": 0.0, "end": 2.0, "text": "I will kill you"}]
    calm = _encoder(seg)
    _agitated(calm, flag=False)
    loud = _encoder(seg)
    _agitated(loud, flag=True)
    path = _tone(tmp_path / "a.wav")
    s_calm, s_loud = calm.encode(path), loud.encode(path)
    assert s_loud["harm_score"] > s_calm["harm_score"] >= 0.9 - 1e-9
    assert s_loud["harm_score"] <= 1.0
    assert loud.encode(path)["elements"][0]["harmful_signal"]


def test_no_speech_scores_zero_even_if_agitated(tmp_path):
    enc = _encoder([])
    _agitated(enc)
    out = enc.encode(_tone(tmp_path / "a.wav"))
    assert out["harm_score"] == 0.0
    assert any("no speech" in w for w in out["warnings"])


# --------------------------------------------------------------------------
# Timestamps
# --------------------------------------------------------------------------

def test_harmful_element_is_placed_at_its_segment_start(tmp_path):
    enc = _encoder([
        {"start": 0.0, "end": 3.0, "text": "hello there everyone"},
        {"start": 7.5, "end": 9.0, "text": "I will kill you"},
    ])
    out = enc.encode(_tone(tmp_path / "a.wav"))
    harmful = [e for e in out["elements"] if e["id"] != "audio_0"]
    assert [e["temporal_position"] for e in harmful] == [7.5]
    assert harmful[0]["text"] == "I will kill you"
    assert [round(s["start"], 1) for s in out["segments"]] == [0.0, 7.5]
    assert out["segments"][1]["harm_score"] > out["segments"][0]["harm_score"]


def test_single_segment_uses_its_start_time(tmp_path):
    enc = _encoder([{"start": 1.25, "end": 3.0, "text": "I will kill you"}])
    out = enc.encode(_tone(tmp_path / "a.wav"))
    assert [e["temporal_position"] for e in out["elements"] if e["id"] != "audio_0"] == [1.25]


def test_context_only_harm_falls_back_to_whole_transcript(tmp_path):
    # Neither half is flagged alone, but the joined transcript is.
    enc = _encoder(
        [{"start": 0.0, "end": 1.0, "text": "I will kill"}, {"start": 4.0, "end": 5.0, "text": "you"}],
        triggers=("kill you",),
    )
    out = enc.encode(_tone(tmp_path / "a.wav"))
    harmful = [e for e in out["elements"] if e["id"] != "audio_0"]
    assert len(harmful) == 1 and harmful[0]["temporal_position"] == 0.0


# --------------------------------------------------------------------------
# Language handling
# --------------------------------------------------------------------------

def test_non_english_speech_adds_a_warning(tmp_path):
    enc = _encoder([{"start": 0.0, "end": 1.0, "text": "namaste"}], language="hi")
    out = enc.encode(_tone(tmp_path / "a.wav"))
    assert any("'hi'" in w for w in out["warnings"])


def test_forced_language_is_passed_to_whisper(tmp_path):
    enc = _encoder([{"start": 0.0, "end": 1.0, "text": "hello"}], forced_language="en")
    enc.encode(_tone(tmp_path / "a.wav"))
    assert enc._whisper.kwargs["language"] == "en"


def test_language_is_not_forced_by_default(tmp_path):
    enc = _encoder([{"start": 0.0, "end": 1.0, "text": "hello"}])
    enc.encode(_tone(tmp_path / "a.wav"))
    assert "language" not in enc._whisper.kwargs


# --------------------------------------------------------------------------
# Acoustic features + embedding
# --------------------------------------------------------------------------

def test_feature_vector_is_scaled_into_unit_range():
    enc = _encoder([])
    vec = enc._feature_vector({
        "rms_energy": 0.07, "spectral_centroid": 3500.0, "pitch_mean": 210.0,
        "pitch_std": 40.0, "pitch_cov": 3.2, "zero_crossing_rate": 0.12,
        "tempo": 140.0, "agitation": 1.0,
    })
    assert len(vec) == 768
    assert all(0.0 <= v <= 1.0 for v in vec[:8])
    assert all(v == 0.0 for v in vec[8:])


def test_features_do_not_depend_on_native_sample_rate(tmp_path):
    enc = _encoder([])
    lo = enc._extract_acoustic_features(_tone(tmp_path / "lo.wav", sr=16000))
    hi = enc._extract_acoustic_features(_tone(tmp_path / "hi.wav", sr=44100))
    assert hi["pitch_mean"] == pytest.approx(lo["pitch_mean"], rel=0.05)
    assert hi["spectral_centroid"] == pytest.approx(lo["spectral_centroid"], rel=0.1)
    assert hi["duration"] == pytest.approx(lo["duration"], rel=0.02)


def test_pitch_is_tracked_inside_the_speech_range(tmp_path):
    enc = _encoder([])
    feats = enc._extract_acoustic_features(_tone(tmp_path / "a.wav", f0=180.0))
    assert feats["pitch_mean"] == pytest.approx(180.0, rel=0.05)
    assert enc._pitch_fmin <= feats["pitch_mean"] <= enc._pitch_fmax


def test_predecoded_samples_skip_the_second_decode(tmp_path, monkeypatch):
    enc = _encoder([])
    y = np.zeros(16000, dtype="float32")
    monkeypatch.setattr(librosa, "load", lambda *a, **k: pytest.fail("decoded twice"))
    feats = enc._extract_acoustic_features(str(tmp_path / "never_opened.wav"), samples=y)
    assert feats["duration"] == pytest.approx(1.0)


def test_pitch_range_coefficients_exist():
    assert get_coefficient("acoustic_pitch_fmin_hz") < get_coefficient("acoustic_pitch_fmax_hz")
