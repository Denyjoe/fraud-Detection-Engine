"""Text machine-learning checks.

* Zero-shot classification with a multilingual NLI model (default
  ``MoritzLaurer/mDeBERTa-v3-base-mnli-xnli``; XNLI includes Swahili, so Swahili
  listings are classified directly without translation).
* Optional Swahili -> English translation with NLLB-200 (off by default, 2.4 GB),
  used to build better English prompts for CLIP and as extra zero-shot input.

The ML scores never block on their own; they feed score fusion / the meta-model and
can send a listing to REVIEW.
"""

import logging
import math
from functools import lru_cache
import re
from typing import Dict, Optional, Tuple

from config.settings import CONFIG
from services.model_registry import pipeline_device, register

logger = logging.getLogger(__name__)

NORMAL_LABEL = "NORMAL"

# Category -> short English label for zero-shot NLI. Short labels scored independently
# (multi_label=True) were measured to be far more reliable on Swahili text than long
# descriptions scored with a softmax across labels.
ZERO_SHOT_LABELS: Dict[str, str] = {
    "DRUGS": "drugs",
    "WEAPONS": "guns",
    "WILDLIFE": "ivory or wild animal skins",
    "FINANCIAL_FRAUD": "fake money or fake documents",
    "STOLEN_GOODS": "stolen phones",
    "SEXUAL": "sex or prostitution",
    "BANNED_TZ": "skin bleaching or HIV cure",
    NORMAL_LABEL: "clothes, food, electronics or household goods",
}
HYPOTHESIS_TEMPLATE = "This advert is selling {}."

_SWAHILI_MARKERS = re.compile(
    r"\b(na|ya|wa|kwa|za|la|cha|vya|hii|bei|nauza|tunauza|inauzwa|mpya|safi|sana|kila|bure|simu|"
    r"nzuri|bidhaa|kutoka|pamoja|haraka|tu|mzigo|ipo|zipo|kali)\b"
)


def looks_swahili(text: str) -> bool:
    """Cheap language heuristic: True when the text contains several Swahili function words.

    Parameters:
        text (str): Listing text.

    Returns:
        bool: True when the text is probably (partly) Swahili.
    """
    words = re.findall(r"[a-z']+", text.lower())
    if not words:
        return False
    hits = sum(1 for w in words if _SWAHILI_MARKERS.fullmatch(w))
    return hits >= 2 or hits / len(words) >= 0.2


def _load_zero_shot():
    """Build the zero-shot pipeline."""
    from transformers import pipeline

    return pipeline(
        "zero-shot-classification",
        model=CONFIG["models"]["text_zero_shot"]["name"],
        device=pipeline_device(),
    )


def _load_translator():
    """NLLB-200 (Swahili -> English) as a tokenizer and model, on the CPU by default
    (``models.translation.device``): titles are short (~1 s each) and the GPU stays free
    for the image models. Kept as model + tokenizer so a translation comes with its own
    confidence (:func:`translate_title`)."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    cfg = CONFIG["models"]["translation"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["name"], src_lang="swh_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["name"])
    device = cfg.get("device", "cpu")
    if device != "cpu":
        model = model.to(pipeline_device() if device == "auto" else device)
    model.eval()
    return tokenizer, model


ZERO_SHOT = register("text_zero_shot", _load_zero_shot, "multilingual zero-shot NLI")
TRANSLATOR = register("translation", _load_translator, "NLLB Swahili->English")


def _generate(text: str, max_new_tokens: int = 64) -> Optional[Tuple[str, float]]:
    bundle = TRANSLATOR.get()
    if bundle is None:
        return None
    tokenizer, model = bundle
    import torch

    try:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids("eng_Latn"),
                                 max_new_tokens=max_new_tokens, num_beams=4, output_scores=True,
                                 return_dict_in_generate=True)
        return (tokenizer.decode(out.sequences[0], skip_special_tokens=True).strip(),
                round(math.exp(float(out.sequences_scores[0])), 4))
    except Exception as exc:
        logger.warning("Translation failed: %s", exc)
        return None


def translate_to_english(text: str) -> Optional[str]:
    """Translate Swahili text to English when the translator is enabled (None otherwise)."""
    if not text.strip() or not looks_swahili(text):
        return None
    out = _generate(text[:600], max_new_tokens=256)
    return out[0] if out else None


def english_words(text: str, min_zipf: float = 3.0) -> bool:
    """True when every word of 3+ letters is common English (``wordfreq``, Zipf >= ``min_zipf``).

    Measured: leather 4.4, boots 4.3, curtains 3.7, fertilizer 3.4; tecno 1.9, azam 2.7,
    kanga 2.2, kariakoo / majani / vitabu 0. A brand or a Swahili word is not English.
    """
    try:
        from wordfreq import zipf_frequency
    except ImportError:
        return False
    words = [w for w in re.findall(r"[a-zA-Z]+", text) if len(w) >= 3]
    return bool(words) and all(zipf_frequency(w.lower(), "en") >= min_zipf for w in words)


@lru_cache(maxsize=4096)
def translate_title(title: str) -> Optional[Tuple[str, float, str]]:
    """What a product title names, in English: ``(english, confidence, how)``.

    ``how`` is ``english`` (already common English words) or ``translated`` (NLLB, with its own
    sequence probability as confidence). None when the translator is off, the output is a
    copy of the input (a brand or a name: "Tecno", "Kariakoo"), or a question ("What is it?":
    the model did not know the word).
    """
    clean = " ".join(title.split())[:120]
    if not clean:
        return None
    if english_words(clean):
        return clean, 1.0, "english"
    out = _generate(clean, max_new_tokens=24)
    if out is None:
        return None
    english, conf = out
    if not english or english.lower().strip(" .!") == clean.lower().strip(" .!") or english.endswith("?"):
        return None
    return english, conf, "translated"


def zero_shot_scores(text: str) -> Optional[Dict[str, float]]:
    """Score ``text`` against every category with the zero-shot model.

    Parameters:
        text (str): Listing text (title + description, optionally with translation).

    Returns:
        Optional[Dict[str, float]]: Independent entailment probability per category
        (incl. ``NORMAL``), or None when the model is disabled/unavailable.
    """
    if not text.strip():
        return None
    model = ZERO_SHOT.get()
    if model is None:
        return None
    labels = list(ZERO_SHOT_LABELS.values())
    try:
        out = model(text[:1000], candidate_labels=labels, hypothesis_template=HYPOTHESIS_TEMPLATE,
                    multi_label=True)
    except Exception as exc:
        logger.warning("Zero-shot inference failed: %s", exc)
        return None
    by_label = dict(zip(out["labels"], out["scores"]))
    return {cat: round(float(by_label[label]), 4) for cat, label in ZERO_SHOT_LABELS.items()}

