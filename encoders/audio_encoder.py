"""CHEM audio encoder.

Analyses an audio clip along two complementary axes:

* **Transcript toxicity** -- Whisper (``base``) transcribes speech; the
  transcript is scored by a reused :class:`TextEncoder` so spoken slurs,
  threats, etc. surface through the same policy machinery as written text.
* **Acoustic agitation** -- librosa extracts low-level acoustic features
  (RMS energy, spectral centroid, pitch via ``pyin``, zero-crossing rate,
  tempo).  Agitation is flagged *statistically* from the intra-clip pitch
  variability (std / mean ratio) against the configured
  ``acoustic_agitation_sigma_ratio`` -- there are no hardcoded acoustic
  thresholds.

What is *said* is the evidence; how it is said can only amplify it.  The final
harm score is the transcript score scaled up by the agitation signal::

    harm = min(1, transcript * (1 + (acoustic_w / transcript_w) * agitation))

so an agitated voice with a harmless transcript stays harmless (a loud football
fan is not hate speech), while a toxic transcript spoken with agitation scores
higher.  The agitation flag only marks the base audio node as a harmful signal
when the transcript also contains a harmful element.

Whisper's segment timestamps are kept: each harmful element carries the start
time (seconds) of the segment it came from, so the graph's temporal edges
reflect when in the clip the harm occurs.

Public API
----------
``AudioEncoder(text_encoder=None, config_path=None, device=None,
whisper_model="base", language=None)``
``AudioEncoder.encode(audio_path) -> dict``
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from utils.config import get_coefficient
from utils.embeddings import to_fixed_dim
from encoders.text_encoder import TextEncoder

#: All audio is analysed at this rate so features do not depend on the file's
#: native sample rate (Whisper also expects 16 kHz).
_SAMPLE_RATE = 16000
#: librosa's default ``max_tempo`` -- used only to scale tempo into 0..1.
_MAX_TEMPO_BPM = 320.0


class AudioEncoder:
    """Encode audio into CHEM elements, blending transcript + acoustic signals.

    Whisper and (a reference to) a :class:`TextEncoder` are held for the
    lifetime of the instance so no model is reloaded per call.

    Parameters
    ----------
    text_encoder : TextEncoder, optional
        A pre-built text encoder to reuse for transcript toxicity.  A new one
        is constructed if not supplied.
    config_path : str, optional
        Override path to ``policy_config.json``.
    device : str, optional
        Torch device string; auto-selected when omitted.
    whisper_model : str, default "base"
        Whisper checkpoint size to load.
    language : str, optional
        Force the spoken language (e.g. ``"en"``).  When omitted Whisper
        auto-detects it, which can misfire on accented speech; set it when the
        language is known.

    Attributes
    ----------
    modality : str
        Always ``"audio"``.
    """

    #: This encoder's fixed modality tag.
    modality = "audio"

    def __init__(
        self,
        text_encoder: Optional[TextEncoder] = None,
        config_path: Optional[str] = None,
        device: Optional[str] = None,
        whisper_model: str = "base",
        language: Optional[str] = None,
    ):
        """Load Whisper once and attach/create a reusable TextEncoder.

        Inputs: optional text encoder, config path, device, whisper size,
        optional forced language.
        Outputs: a ready ``AudioEncoder`` instance.
        """
        import torch
        import whisper  # openai-whisper

        self._config_path = config_path
        self._language = language
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        print(
            f"[CHEM][audio_encoder] Loading Whisper '{whisper_model}' "
            f"on device={self.device} ..."
        )
        self._whisper = whisper.load_model(whisper_model, device=self.device)

        # Reuse an existing TextEncoder if provided, else build one so that
        # transcript toxicity flows through identical policy logic as text.
        if text_encoder is not None:
            print("[CHEM][audio_encoder] Reusing provided TextEncoder.")
            self._text_encoder = text_encoder
        else:
            print("[CHEM][audio_encoder] No TextEncoder provided; building one.")
            self._text_encoder = TextEncoder(config_path=config_path, device=device)

        # Config-driven blend weights and the statistical agitation threshold.
        self._w_transcript = float(get_coefficient("audio_transcript_weight", config_path))
        self._w_acoustic = float(get_coefficient("audio_acoustic_weight", config_path))
        self._agitation_sigma_ratio = float(
            get_coefficient("acoustic_agitation_sigma_ratio", config_path)
        )
        # Speech pitch search range.  C2-C7 (the old range) invites octave
        # errors that inflate pitch variability and fake "agitation".
        self._pitch_fmin = float(get_coefficient("acoustic_pitch_fmin_hz", config_path))
        self._pitch_fmax = float(get_coefficient("acoustic_pitch_fmax_hz", config_path))

        print(
            f"[CHEM][audio_encoder] Ready. weights(transcript={self._w_transcript}, "
            f"acoustic={self._w_acoustic}) sigma_ratio={self._agitation_sigma_ratio}"
        )

    # ------------------------------------------------------------------ utils
    def _extract_acoustic_features(self, audio_path: str, samples: Any = None) -> Dict[str, Any]:
        """Extract librosa acoustic features and a statistical agitation flag.

        Features: mean RMS energy, mean spectral centroid, pitch mean/std
        (via ``librosa.pyin``), zero-crossing rate, tempo, and clip duration.
        Agitation is flagged when the pitch coefficient of variation
        (std / mean) exceeds ``acoustic_agitation_sigma_ratio`` -- a purely
        relative, per-clip statistic with no hardcoded frequency thresholds.

        Inputs: path to an audio file, and optionally the already-decoded
        16 kHz mono samples (avoids decoding the file a second time).
        Outputs: a dict of features plus ``agitation`` (float in 0..1) and
        ``agitated`` (bool) and ``duration`` (seconds).
        """
        import librosa
        import numpy as np

        # Always analyse 16 kHz mono so features do not depend on the file's
        # native sample rate.
        sr = _SAMPLE_RATE
        if samples is not None:
            y = np.asarray(samples, dtype=np.float32)
        else:
            y, _ = librosa.load(audio_path, sr=sr, mono=True)
        duration = float(librosa.get_duration(y=y, sr=sr)) if len(y) else 0.0

        if len(y) == 0:
            return {
                "rms_energy": 0.0,
                "spectral_centroid": 0.0,
                "pitch_mean": 0.0,
                "pitch_std": 0.0,
                "zero_crossing_rate": 0.0,
                "tempo": 0.0,
                "duration": 0.0,
                "agitation": 0.0,
                "agitated": False,
            }

        # RMS energy (loudness proxy).
        rms = float(np.mean(librosa.feature.rms(y=y)))
        # Spectral centroid (brightness / sharpness proxy).
        centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        # Zero-crossing rate (noisiness proxy).
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)))
        # Tempo (rhythmic intensity proxy).
        try:
            try:  # librosa >= 0.10 moved tempo(); beat.tempo is deprecated.
                from librosa.feature.rhythm import tempo as _tempo
            except ImportError:  # pragma: no cover - older librosa
                from librosa.beat import tempo as _tempo
            tempo = float(np.atleast_1d(_tempo(y=y, sr=sr))[0])
        except Exception:
            tempo = 0.0

        # Pitch track via probabilistic YIN; drop unvoiced (NaN) frames.
        try:
            f0, _voiced, _prob = librosa.pyin(
                y,
                fmin=self._pitch_fmin,
                fmax=self._pitch_fmax,
                sr=sr,
            )
            voiced = f0[~np.isnan(f0)] if f0 is not None else np.array([])
        except Exception:
            voiced = np.array([])

        if voiced.size > 1:
            pitch_mean = float(np.mean(voiced))
            pitch_std = float(np.std(voiced))
        else:
            pitch_mean = float(voiced[0]) if voiced.size == 1 else 0.0
            pitch_std = 0.0

        # STATISTICAL agitation: coefficient of variation of the pitch track.
        # High relative pitch variability => agitated / shouting-like prosody.
        if pitch_mean > 1e-6:
            cov = pitch_std / pitch_mean
        else:
            cov = 0.0
        agitated = cov > self._agitation_sigma_ratio
        # Normalise the CoV against the threshold into a bounded 0..1 signal.
        agitation = float(min(1.0, cov / self._agitation_sigma_ratio)) if self._agitation_sigma_ratio > 0 else 0.0

        return {
            "rms_energy": rms,
            "spectral_centroid": centroid,
            "pitch_mean": pitch_mean,
            "pitch_std": pitch_std,
            "pitch_cov": float(cov),
            "zero_crossing_rate": zcr,
            "tempo": tempo,
            "duration": duration,
            "agitation": agitation,
            "agitated": bool(agitated),
        }

    def _feature_vector(self, features: Dict[str, Any]) -> List[float]:
        """Turn the acoustic feature dict into a fixed 768-d node embedding.

        Every feature is scaled into 0..1 first (centroid by the Nyquist
        frequency, pitch by the configured pitch ceiling, tempo by librosa's
        max tempo).  Raw values differ by orders of magnitude (centroid in the
        thousands vs. RMS near 0.05) and would otherwise swamp the rest of the
        GAT input.  Feature order is unchanged so SHAP indices stay stable.

        Inputs: the acoustic feature dict from :meth:`_extract_acoustic_features`.
        Outputs: list[float] length 768 (small feature vector, zero-padded).
        """

        def unit(value: float, scale: float = 1.0) -> float:
            return min(1.0, max(0.0, float(value) / scale)) if scale > 0 else 0.0

        raw = [
            unit(features.get("rms_energy", 0.0)),
            unit(features.get("spectral_centroid", 0.0), _SAMPLE_RATE / 2.0),
            unit(features.get("pitch_mean", 0.0), self._pitch_fmax),
            unit(features.get("pitch_std", 0.0), self._pitch_fmax),
            unit(features.get("pitch_cov", 0.0)),
            unit(features.get("zero_crossing_rate", 0.0)),
            unit(features.get("tempo", 0.0), _MAX_TEMPO_BPM),
            unit(features.get("agitation", 0.0)),
        ]
        return to_fixed_dim(raw)

    def _timed_harmful_elements(
        self,
        segments: List[Dict[str, Any]],
        text_result: Dict[str, Any],
    ) -> Tuple[List[Tuple[Dict[str, Any], float, str]], List[Dict[str, Any]]]:
        """Attach a start time to each harmful transcript element.

        With several Whisper segments, each segment is scored on its own so a
        harmful element is placed at the moment it was spoken.  With one (or
        no) segment, or when no single segment is flagged on its own, the
        whole-transcript elements are used at the first segment's start.

        Returns ``(placed, segment_rows)`` where ``placed`` is a list of
        ``(element, start_seconds, text)`` and ``segment_rows`` describes every
        scored segment (``start``, ``end``, ``text``, ``harm_score``).
        """
        whole = [e for e in text_result.get("elements", []) if e.get("harmful_signal", False)]
        first_start = float(segments[0].get("start", 0.0)) if segments else 0.0
        whole_text = " ".join((s.get("text") or "").strip() for s in segments).strip()

        if len(segments) <= 1:
            rows = [
                {
                    "start": first_start,
                    "end": float(segments[0].get("end", first_start)) if segments else 0.0,
                    "text": whole_text,
                    "harm_score": float(text_result.get("harm_score", 0.0)),
                }
            ] if segments else []
            return [(e, first_start, whole_text) for e in whole], rows

        placed: List[Tuple[Dict[str, Any], float, str]] = []
        rows: List[Dict[str, Any]] = []
        for seg in segments:
            seg_text = (seg.get("text") or "").strip()
            if not seg_text:
                continue
            seg_res = self._text_encoder.encode(seg_text)
            start = float(seg.get("start", 0.0))
            rows.append(
                {
                    "start": start,
                    "end": float(seg.get("end", start)),
                    "text": seg_text,
                    "harm_score": float(seg_res.get("harm_score", 0.0)),
                }
            )
            for el in seg_res.get("elements", []):
                if el.get("harmful_signal", False):
                    placed.append((el, start, seg_text))

        if not placed and whole:
            # Harmful only in context of the full transcript: keep the signal.
            placed = [(e, first_start, whole_text) for e in whole]
        return placed, rows

    # ------------------------------------------------------------------ encode
    def encode(self, audio_path: str) -> Dict[str, Any]:
        """Transcribe, score toxicity, and analyse acoustics for one clip.

        Inputs
        ------
        audio_path : str
            Path to an audio file readable by Whisper / librosa.

        Outputs
        -------
        dict
            ``{"elements": [...], "harm_score": float, "transcript": str,
               "language": str, "acoustic_features": dict,
               "modality": "audio"}``.  Every element carries a
            ``temporal_position`` (seconds).
        """
        print(f"[CHEM][audio_encoder] encode() path={audio_path}")

        # --- Transcription ---------------------------------------------------
        # Failures here used to be swallowed, which looked like "audio is
        # silent / harmless".  Every problem is now collected in ``warnings``
        # and returned so the API/UI can show it.
        transcript = ""
        language = "unknown"
        warnings: List[str] = []
        samples: Any = None
        segments: List[Dict[str, Any]] = []

        # Decode ourselves (soundfile/librosa) and hand Whisper a 16 kHz mono
        # array.  Whisper's own file loader shells out to the ``ffmpeg``
        # binary and raises if it is not installed; this avoids that for
        # wav/flac/ogg and most mp3 files.
        audio_input: Any = audio_path
        try:
            import librosa

            samples, _sr = librosa.load(audio_path, sr=_SAMPLE_RATE, mono=True)
            if samples is not None and len(samples) > 0:
                audio_input = samples
            else:
                samples = None
                warnings.append("the audio file decoded to zero samples (empty file?).")
        except Exception as exc:
            samples = None
            warnings.append(
                f"could not decode the file with librosa ({type(exc).__name__}: {exc}); "
                "falling back to Whisper's ffmpeg loader."
            )

        try:
            decode_opts: Dict[str, Any] = {"fp16": (self.device == "cuda")}
            if self._language:
                decode_opts["language"] = self._language
            result = self._whisper.transcribe(audio_input, **decode_opts)
            transcript = (result.get("text") or "").strip()
            language = result.get("language", self._language or "unknown")
            segments = [s for s in (result.get("segments") or []) if isinstance(s, dict)]
            if not transcript:
                warnings.append("no speech was detected in the audio.")
            elif language not in ("en", "unknown"):
                warnings.append(
                    f"speech was detected as '{language}', but toxicity is scored "
                    "with English models, so the result may be unreliable "
                    "(pass language='en' if the speech is English)."
                )
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            if "ffmpeg" in msg.lower() or isinstance(exc, FileNotFoundError):
                msg += " -- install ffmpeg (https://ffmpeg.org) or upload a .wav file."
            warnings.append(f"transcription failed: {msg}")
            print(f"[CHEM][audio_encoder] Whisper transcription failed: {msg}")

        # --- Transcript toxicity via the reused TextEncoder ------------------
        text_result = self._text_encoder.encode(transcript) if transcript else {
            "elements": [],
            "harm_score": 0.0,
        }
        transcript_harm = float(text_result.get("harm_score", 0.0))

        # --- Acoustic feature extraction ------------------------------------
        try:
            features = self._extract_acoustic_features(audio_path, samples=samples)
        except Exception as exc:
            print(f"[CHEM][audio_encoder] Acoustic extraction failed: {exc}")
            warnings.append(
                f"acoustic analysis failed ({type(exc).__name__}: {exc}); "
                "only the transcript was scored."
            )
            features = {
                "rms_energy": 0.0,
                "spectral_centroid": 0.0,
                "pitch_mean": 0.0,
                "pitch_std": 0.0,
                "pitch_cov": 0.0,
                "zero_crossing_rate": 0.0,
                "tempo": 0.0,
                "duration": 0.0,
                "agitation": 0.0,
                "agitated": False,
            }
        acoustic_harm = float(features.get("agitation", 0.0))
        duration = float(features.get("duration", 0.0))

        # --- Combine into a single harm score -------------------------------
        # What is *said* is the evidence; an agitated voice can only amplify
        # it.  The old blend ``max(t, 0.7*t + 0.3*agitation)`` let a harmless
        # transcript (0.05) with an agitated voice reach 0.335, above the
        # scorer's audio cut-off, so loud-but-innocent speech was flagged.
        # Scaling the transcript score keeps both configured weights in play
        # (acoustic_w / transcript_w is the maximum relative boost) and leaves
        # a harmless transcript harmless.
        boost = (self._w_acoustic / self._w_transcript) if self._w_transcript > 0 else 0.0
        harm_score = min(1.0, transcript_harm * (1.0 + boost * acoustic_harm))

        # Harmful transcript elements, each placed at the time it was spoken.
        placed, segment_rows = self._timed_harmful_elements(segments, text_result)

        # --- Build elements (all with temporal_position) --------------------
        elements: List[Dict[str, Any]] = []
        idx = 0

        # (a) Base audio node carrying the acoustic feature embedding.  Agitation
        #     only counts as a harmful signal when the words are harmful too.
        elements.append(
            {
                "id": f"audio_{idx}",
                "label": "audio",
                "type": "audio",
                "embedding": self._feature_vector(features),
                "confidence": 1.0,
                "harmful_signal": bool(features.get("agitated", False)) and bool(placed),
                "full_label": (
                    "acoustically agitated speech"
                    if features.get("agitated")
                    else "audio segment"
                ),
                "modality": self.modality,
                "temporal_position": 0.0,
                "text": transcript,
                "language": language,
                "acoustic_features": features,
            }
        )
        idx += 1

        # (b) Re-emit transcript-derived text elements as audio-modality nodes
        #     so downstream graph edges see them under this clip's timeline.
        #     The plain base text node is skipped (the audio base node above
        #     already represents the clip); only harmful elements are kept.
        for tel, start, seg_text in placed:
            el = dict(tel)
            el["id"] = f"audio_{idx}"
            el["modality"] = self.modality
            el["temporal_position"] = float(start)
            el["text"] = seg_text or transcript
            el["language"] = language
            elements.append(el)
            idx += 1

        print(
            f"[CHEM][audio_encoder] -> lang={language} transcript_harm={transcript_harm:.4f} "
            f"acoustic_harm={acoustic_harm:.4f} harm_score={harm_score:.4f} "
            f"duration={duration:.2f}s elements={len(elements)}"
        )
        return {
            "elements": elements,
            "harm_score": float(harm_score),
            "transcript_harm_score": float(transcript_harm),
            "acoustic_harm_score": float(acoustic_harm),
            "transcript": transcript,
            "language": language,
            "segments": segment_rows,
            "acoustic_features": features,
            "warnings": warnings,
            "modality": self.modality,
        }
