"""Voice catalogue.

Kokoro ships 55 voice packs. Each is a (510, 1, 256) float32 tensor: one style
vector per phoneme-token count, so the prosody is conditioned on utterance
length. Naming is ``<lang><gender>_<name>``.
"""

from __future__ import annotations

from dataclasses import dataclass

_LANG = {
    "a": ("en-US", "American English"),
    "b": ("en-GB", "British English"),
    "e": ("es", "Spanish"),
    "f": ("fr-FR", "French"),
    "h": ("hi", "Hindi"),
    "i": ("it", "Italian"),
    "j": ("ja", "Japanese"),
    "p": ("pt-BR", "Brazilian Portuguese"),
    "z": ("zh", "Mandarin Chinese"),
}


@dataclass(frozen=True)
class Voice:
    id: str
    name: str
    gender: str
    locale: str
    language: str
    quality: str = "b"

    @property
    def is_english(self) -> bool:
        return self.locale.startswith("en")


# Grades published with the Kokoro v1.0 release; higher is more training data.
_QUALITY = {
    "af_heart": "a", "af_bella": "a-", "af_nicole": "b-", "af_aoede": "c+",
    "af_kore": "c+", "af_sarah": "c+", "af_nova": "c", "af_sky": "c-",
    "af_alloy": "c", "af_jessica": "d", "af_river": "d",
    "am_fenrir": "c+", "am_michael": "c+", "am_puck": "c+", "am_echo": "d",
    "am_eric": "d", "am_liam": "d", "am_onyx": "d", "am_santa": "d-",
    "am_adam": "f+",
    "bf_emma": "b-", "bf_isabella": "c", "bm_george": "c", "bm_fable": "c",
    "bm_lewis": "d+", "bf_alice": "d", "bf_lily": "d", "bm_daniel": "d",
}

_IDS = (
    "af_alloy af_aoede af_bella af_heart af_jessica af_kore af_nicole af_nova "
    "af_river af_sarah af_sky am_adam am_echo am_eric am_fenrir am_liam "
    "am_michael am_onyx am_puck am_santa bf_alice bf_emma bf_isabella bf_lily "
    "bm_daniel bm_fable bm_george bm_lewis ef_dora em_alex em_santa ff_siwis "
    "hf_alpha hf_beta hm_omega hm_psi if_sara im_nicola jf_alpha "
    "jf_gongitsune jf_nezumi jf_tebukuro jm_kumo pf_dora pm_alex pm_santa "
    "zf_xiaobei zf_xiaoni zf_xiaoxiao zf_xiaoyi zm_yunjian zm_yunxi "
    "zm_yunxia zm_yunyang"
).split()


def _build() -> dict[str, Voice]:
    out: dict[str, Voice] = {}
    for vid in _IDS:
        lang_code, gender_code = vid[0], vid[1]
        locale, language = _LANG.get(lang_code, ("en-US", "English"))
        out[vid] = Voice(
            id=vid,
            name=vid.split("_", 1)[1].capitalize(),
            gender={"f": "female", "m": "male"}.get(gender_code, "unknown"),
            locale=locale,
            language=language,
            quality=_QUALITY.get(vid, "c"),
        )
    return out


VOICES: dict[str, Voice] = _build()

# Curated shortlist for conversational agents: high grade, natural at speed.
RECOMMENDED = ("af_heart", "af_bella", "am_puck", "am_fenrir", "bf_emma", "am_michael")


def resolve(voice_id: str | None, default: str) -> str:
    if not voice_id:
        return default
    vid = voice_id.strip()
    if vid in VOICES:
        return vid
    lowered = vid.lower()
    if lowered in VOICES:
        return lowered
    for candidate in VOICES.values():
        if candidate.name.lower() == lowered:
            return candidate.id
    raise KeyError(voice_id)


def catalog(english_only: bool = False) -> list[dict[str, object]]:
    items = [v for v in VOICES.values() if not english_only or v.is_english]
    return [
        {
            "id": v.id,
            "name": v.name,
            "gender": v.gender,
            "locale": v.locale,
            "language": v.language,
            "quality": v.quality,
            "recommended": v.id in RECOMMENDED,
        }
        for v in items
    ]
