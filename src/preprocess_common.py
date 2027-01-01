"""Persian text preprocessing for the multi-domain sentiment benchmark.

The whole pipeline is flag-driven so the ablation study can turn individual
normalisation steps on/off (see src/build_unified_dataset.py).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from hazm import Normalizer

# ---------------------------------------------------------------------------
# character tables
# ---------------------------------------------------------------------------
ARABIC_TO_PERSIAN = {
    "\u064a": "\u06cc",  # ي -> ی
    "\u0649": "\u06cc",  # ى -> ی
    "\u0643": "\u06a9",  # ك -> ک
    "\u0629": "\u0647",  # ة -> ه
    "\u0624": "\u0648",  # ؤ -> و
    "\u0623": "\u0627",  # أ -> ا
    "\u0625": "\u0627",  # إ -> ا
    "\u0622": "\u0627",  # آ -> ا
    "\u0671": "\u0627",  # ٱ -> ا
}

DIACRITICS = re.compile(r"[\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")

_DIGIT_SRC = "\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9" \
    "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"
_DIGIT_DST = "0123456789" * 2
LATIN_DIGITS = str.maketrans(_DIGIT_SRC, _DIGIT_DST)

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
MENTION_RE = re.compile(r"[@#]\w+")
MULTISPACE_RE = re.compile(r"\s+")
REPEAT_RE = re.compile(r"(.)\1{2,}")  # 3+ repeats -> 2

EMOJI_RE = re.compile(
    "["
    "\U0001f300-\U0001faff"
    "\U0001f1e6-\U0001f1ff"
    "\u2600-\u27bf"
    "\ufe0f"
    "]"
)

# ---------------------------------------------------------------------------
# stop words (subset of hazm's list, inlined to avoid an external data file)
# ---------------------------------------------------------------------------
_STOP_LIST = [
    "و", "در", "به", "از", "كه", "که", "اين", "این", "را", "با", "است",
    "برای", "آن", "يك", "یک", "خود", "تا", "کرد", "بر", "نيز", "نیز",
    "گفت", "می", "او", "وی", "همین", "ولی", "روی", "شد", "داشته", "دارند",
    "ايا", "آیا", "فر", "هنگام", "خواهند", "بودند", "باید", "شوند", "باشد",
    "تواند", "انان", "همه", "اما", "اگر", "يا", "یا", "هر", "چه", "حتی",
]
STOP_WORDS = set(_STOP_LIST)


@dataclass
class PreprocessConfig:
    """Switches for every repetitive normalisation decision."""

    urls: bool = True
    mentions: bool = True
    digits: bool = True
    arabic_chars: bool = True
    diacritics: bool = True
    zwnj_to_space: bool = True
    hazm_normalizer: bool = True
    emoji_keep: bool = False
    collapse_repeats: bool = True
    stopwords: bool = False
    min_len: int = 1

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class PersianPreprocessor:
    """Configurable normaliser; `hazm` handles the morphological fixes."""

    config: PreprocessConfig = field(default_factory=PreprocessConfig)
    _normalizer: Normalizer = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._normalizer = Normalizer()

    # ------------------------------------------------------------------
    def _emoji(self, text: str) -> str:
        if self.config.emoji_keep:
            return EMOJI_RE.sub(lambda m: f" {m.group(0)} ", text)
        return EMOJI_RE.sub(" ", text)

    def clean(self, text: str) -> str:
        c = self.config
        if not isinstance(text, str):
            text = "" if text is None else str(text)
        if c.urls:
            text = URL_RE.sub(" URL ", text)
            text = EMAIL_RE.sub(" EMAIL ", text)
        if c.mentions:
            text = MENTION_RE.sub(" TAG ", text)
        text = self._emoji(text)
        if c.digits:
            text = text.translate(LATIN_DIGITS)
        if c.arabic_chars:
            text = text.translate(str.maketrans(ARABIC_TO_PERSIAN))
        if c.diacritics:
            text = DIACRITICS.sub("", text)
        # hazm's normaliser: half-space handling, spacing, ...
        if c.hazm_normalizer:
            text = self._normalizer.normalize(text)
        if c.zwnj_to_space:
            text = text.replace("\u200c", " ")
        if c.collapse_repeats:
            text = REPEAT_RE.sub(r"\1\1", text)
        text = MULTISPACE_RE.sub(" ", text).strip()
        if c.stopwords:
            text = " ".join(w for w in text.split() if w not in STOP_WORDS)
        return text

    def __call__(self, text: str) -> str:
        return self.clean(text)
