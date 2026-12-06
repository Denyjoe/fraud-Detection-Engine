"""Store policy: every listing is allowed or refused at once; nothing waits for a person.

The checks (moderation_layer1.py, fusion.py) still grade the evidence ALLOW / REVIEW / BLOCK /
ESCALATE. With ``decision.policy = "binary"`` (config.json; PamoStore's setting) ``POST /moderate``
turns that into two outcomes:

``BLOCK``     any BLOCK signal, and any REVIEW signal that names prohibited content found by a
              rule or an image model: nudity, drugs, weapons, wildlife, counterfeit money or
              documents, products banned in Tanzania, contraband in a photo, an unreadable file.
              Categories in ``decision.binary_block_categories``.
``ALLOW``     everything else. When REVIEW-level evidence remains (the photo does not match the
              title, a screenshot instead of a product photo, a phone number or WhatsApp, scam or
              stolen-device wording, the text model alone, several weak signals together) the
              listing goes live but is marked **suspicious**, with a 0-100 risk rating and an
              explanation, for the fraud dashboard (``/admin``).
``ESCALATE``  unchanged: a child-safety signal. The store hides the listing for its safety lead.

When the nudity models could not run, the answer is ``retry`` (the API answers 503): the store
keeps the listing hidden and asks again. An unchecked photo is never allowed.

``engine_decision`` keeps what the checks graded, so the dashboard can show both.
"""

from typing import Any, Dict, List, Optional

from config.settings import CONFIG, DECISION_ALLOW, DECISION_BLOCK, DECISION_ESCALATE, DECISION_REVIEW
from services.fusion import (
    CAT_CHILD_SAFETY,
    CAT_CONTACT,
    CAT_FILE,
    CAT_MISMATCH,
    CAT_NON_PRODUCT,
    CAT_UNCHECKED,
    _EN_MESSAGES,
)
from services.lexicon import get_lexicon

DEFAULT_BLOCK_CATEGORIES = ["DRUGS", "SEXUAL", "WEAPONS", "WILDLIFE", "FINANCIAL_FRAUD", "BANNED_TZ", CAT_FILE]
# Evidence from these sources is a rule or an image model, never the text model alone.
RULE_SOURCES = {"text", "ocr", "audio", "image", "video", "hash", "file"}

LEVELS = (("low", 0), ("medium", 30), ("high", 60), ("critical", 85))

# What each finding means, for the person reading the dashboard: the risk it stands for and what to do.
LABELS: Dict[str, str] = {
    "DRUGS": "Illegal drugs",
    "SEXUAL": "Nudity or sexual content",
    "WEAPONS": "Weapons or ammunition",
    "WILDLIFE": "Protected wildlife products",
    "FINANCIAL_FRAUD": "Counterfeit money, fake documents or card fraud",
    "BANNED_TZ": "Product banned in Tanzania",
    "SCAM": "Scam or pyramid-scheme wording",
    "STOLEN_GOODS": "Possibly stolen or tampered device",
    CAT_CONTACT: "Pushes buyers off the platform",
    CAT_MISMATCH: "Photo does not match the product",
    CAT_NON_PRODUCT: "Screenshot or document instead of a product photo",
    CAT_FILE: "Unreadable or unsupported file",
    CAT_CHILD_SAFETY: "Child-safety signal",
    "COMBINED": "Several weak signals together",
    "BANNED_IMAGE": "Previously banned image",
}

WHY: Dict[str, str] = {
    "DRUGS": "Selling narcotics (bangi, mirungi, heroin, cocaine and their slang) is a crime under the Drug Control and Enforcement Act.",
    "SEXUAL": "Nudity and pornography are not allowed on a shop and are illegal to publish in Tanzania.",
    "WEAPONS": "Firearms, ammunition and weapons need a licence and cannot be sold on PamoStore.",
    "WILDLIFE": "Ivory, rhino horn, skins and other government trophies are protected by the Wildlife Conservation Act.",
    "FINANCIAL_FRAUD": "Counterfeit notes, fake documents and card data are financial crimes.",
    "BANNED_TZ": "This product is banned or restricted in Tanzania (for example skin-bleaching creams or plastic bags).",
    "SCAM": "Promises of guaranteed returns, 'send money first' and pyramid wording are the usual set-up of investment scams.",
    "STOLEN_GOODS": "IMEI changes, FRP bypass and 'no box, no receipt' are common signs of stolen or tampered phones.",
    CAT_CONTACT: "A phone number, WhatsApp, Telegram or outside link moves the sale outside PamoPay's buyer protection; it is the most common set-up for advance-payment fraud.",
    CAT_MISMATCH: "The photo shows something other than the item the title names. Unrelated or borrowed photos are used to bait buyers, hide what is really sent, or game search results.",
    CAT_NON_PRODUCT: "Screenshots, receipts and copied adverts suggest a seller who does not hold the item, or fake proof of payment.",
    CAT_FILE: "A file the engine cannot open cannot be checked for nudity or contraband.",
    CAT_CHILD_SAFETY: "A child-safety signal: the listing is hidden and goes to the safety lead only.",
    "COMBINED": "No single check is conclusive, but several small signals together are unusual for an honest listing.",
    "BANNED_IMAGE": "The picture matches one already removed from the platform.",
}

ACTION: Dict[str, str] = {
    CAT_CONTACT: "Watch for buyer complaints; repeated use is a reason to warn or suspend the shop.",
    CAT_MISMATCH: "Compare with the shop's other listings. If it repeats, or buyers complain about this item, warn or suspend the shop.",
    CAT_NON_PRODUCT: "Ask the seller for a real photo of the item if the listing gets orders.",
    "SCAM": "Check the shop's sales and payouts before money leaves PamoPay.",
    "STOLEN_GOODS": "Check the seller's identity and the device's IMEI if it sells.",
    "COMBINED": "Keep an eye on the shop; no action needed on its own.",
}

# Base risk (0-100) and how much the signal's own score adds, for findings that stay ALLOW.
WEIGHTS: Dict[str, tuple] = {
    CAT_CONTACT: (45, 25),
    CAT_MISMATCH: (40, 35),
    CAT_NON_PRODUCT: (30, 25),
    "SCAM": (55, 25),
    "STOLEN_GOODS": (55, 25),
    CAT_CHILD_SAFETY: (50, 0),
    "COMBINED": (35, 30),
}


def policy() -> str:
    """``binary`` (allow or refuse, PamoStore) or ``tiered`` (the engine's original four outcomes)."""
    return str(CONFIG.get("decision", {}).get("policy", "tiered")).lower()


def block_categories() -> set:
    return set(CONFIG.get("decision", {}).get("binary_block_categories", DEFAULT_BLOCK_CATEGORIES))


def level_of(risk: int) -> str:
    """``low`` / ``medium`` / ``high`` / ``critical`` for a 0-100 risk score."""
    name = "low"
    for label, floor in LEVELS:
        if risk >= floor:
            name = label
    return name


def label_of(category: str) -> str:
    if category in LABELS:
        return LABELS[category]
    try:
        return get_lexicon().label(category).capitalize()
    except Exception:  # noqa: BLE001 - an unknown category is shown by its code
        return category.replace("_", " ").capitalize()


def _blocks(reason: Dict[str, Any], corroborated: frozenset = frozenset()) -> bool:
    """Does this REVIEW-or-worse reason refuse the listing under the binary policy?

    The text model alone never refuses; it does when a word of the same category backs it
    (``corroborated``: a listing titled just "gun" that the model reads as a weapon at 95%+).
    """
    level = reason.get("level")
    if level in (DECISION_BLOCK, DECISION_ESCALATE):
        return True
    if level != DECISION_REVIEW or reason.get("category") not in block_categories():
        return False
    if reason.get("source") == "text_ml":
        return reason.get("category") in corroborated
    return reason.get("source") in RULE_SOURCES


def _corroborated(reasons: List[Dict[str, Any]]) -> frozenset:
    """Categories that a lexicon word (even a weak one) names in the listing's text or photo text."""
    return frozenset(r.get("category") for r in reasons if r.get("source") in ("text", "ocr", "audio"))


def _model_backed(result: Dict[str, Any], backed: frozenset) -> List[Dict[str, Any]]:
    """A prohibited word that alone is ambiguous ("gun", "weed"), which the text model reads as that
    category at ``decision.binary_model_backed_min`` (0.90) or more: a REVIEW finding that refuses.

    Measured: "Gun" 0.94 and "Weed" 0.93 as weapons/drugs; "Spray gun ya rangi" 0.85, "Glue gun" 0.69,
    "Weed killer" 0.76, "Toy gun ya watoto" 0.58.
    """
    zs = result.get("zero_shot") or {}
    floor = float(CONFIG.get("decision", {}).get("binary_model_backed_min", 0.90))
    have = {(r.get("source"), r.get("category")) for r in result.get("reasons") or []}
    out = []
    for cat in sorted(backed & block_categories()):
        prob = float(zs.get(cat, 0.0))
        if prob >= floor and float(zs.get("NORMAL", 1.0)) <= 0.15 and ("text_ml", cat) not in have:
            out.append({"source": "text_ml", "category": cat, "level": DECISION_REVIEW, "score": round(prob * 0.6, 4),
                        "detail": f"text model: listing looks like {get_lexicon().label(cat)} ({prob:.0%}), and a word in it names it"})
    return out


def _finding(reason: Dict[str, Any], outcome: str) -> Dict[str, Any]:
    """One reason as the dashboard explains it."""
    cat = str(reason.get("category", ""))
    key = "COMBINED" if reason.get("source") in ("fusion", "meta_model") else cat
    score = float(reason.get("score") or 0.0)
    if outcome == DECISION_BLOCK:
        risk = int(round(85 + 15 * min(1.0, score)))
    else:
        base, extra = WEIGHTS.get(key, (35, 30))
        risk = int(round(base + extra * min(1.0, score)))
        risk = min(risk, 84)
    source = reason.get("source")
    found_in = "photo" if source in ("image", "video", "ocr", "hash") else "text" if source in ("text", "audio", "text_ml") else "listing"
    out = {
        "category": cat,
        "label": label_of(key),
        "outcome": outcome,
        "risk": risk,
        "detail": reason.get("detail", ""),
        "why": WHY.get(key, WHY.get(cat, "")),
        "action": "Refused automatically; nothing was published." if outcome == DECISION_BLOCK else ACTION.get(key, ACTION.get(cat, "Keep an eye on the shop.")),
        "found_in": found_in,
        "source": source,
    }
    if reason.get("source") == "text_ml":
        out["label"] = f"Text model: {label_of(cat).lower()}"
        out["why"] = ("The language model is sure the listing sells this, and a word in it agrees." if outcome == DECISION_BLOCK
                      else "The language model reads the listing as prohibited, but no word in it confirms that, so it is not refused on that alone.")
    if reason.get("file"):
        out["file"] = reason["file"]
    return out


def _block_messages(blocking: List[Dict[str, Any]]) -> tuple:
    """Seller messages (Swahili, English) for a refusal, from the strongest blocking reason."""
    lex = get_lexicon()
    sw = lex.seller_messages
    top = max(blocking, key=lambda r: float(r.get("score") or 0.0), default=None)
    if top is not None and top.get("source") in ("image", "video", "hash"):
        key = "BLOCK_IMAGE"
        return sw.get(key, sw.get(DECISION_BLOCK, "")), _EN_MESSAGES[key]
    if top is not None and top.get("category") in lex.categories:
        cat = top["category"]
        return (sw.get(DECISION_BLOCK, "").format(label_sw=lex.label(cat, "sw"), label_en=lex.label(cat)),
                _EN_MESSAGES[DECISION_BLOCK].format(label_en=lex.label(cat)))
    return sw.get("BLOCK_GENERIC", sw.get(DECISION_BLOCK, "")), _EN_MESSAGES["BLOCK_GENERIC"]


def apply(result: Dict[str, Any]) -> Dict[str, Any]:
    """Add the risk rating to a Layer 1 result and, under the binary policy, settle its outcome.

    Always adds ``engine_decision``, ``risk_score`` (0-100), ``risk_level``, ``suspicious`` and
    ``findings``. Under ``binary`` it also rewrites ``decision``, ``categories`` and the seller
    messages, and sets ``retry`` when the nudity models could not run.
    """
    graded = result["decision"]
    reasons: List[Dict[str, Any]] = list(result.get("reasons") or [])
    result["engine_decision"] = graded
    result["policy"] = policy()
    backed = _corroborated(reasons) | frozenset(result.get("lexicon_categories") or [])
    if policy() == "binary":
        reasons = reasons + _model_backed(result, backed)
        result["reasons"] = reasons
    actionable = [r for r in reasons if r.get("level") in (DECISION_REVIEW, DECISION_BLOCK, DECISION_ESCALATE)]

    if policy() == "binary":
        if graded == DECISION_ESCALATE:
            decision = DECISION_ESCALATE
        elif any(_blocks(r, backed) for r in actionable):
            decision = DECISION_BLOCK
        else:
            decision = DECISION_ALLOW
        result["retry"] = decision != DECISION_BLOCK and graded != DECISION_ESCALATE and any(
            r.get("category") == CAT_UNCHECKED for r in actionable)
    else:
        decision = graded
        result["retry"] = False

    findings: List[Dict[str, Any]] = []
    for r in actionable:
        if r.get("category") in (CAT_UNCHECKED, "YOUTH_INDICATOR"):
            continue
        outcome = DECISION_BLOCK if (decision in (DECISION_BLOCK, DECISION_ESCALATE) and _blocks(r, backed)) else DECISION_ALLOW
        if policy() != "binary":
            outcome = r.get("level", DECISION_REVIEW)
        findings.append(_finding(r, outcome))
    findings.sort(key=lambda f: -f["risk"])

    if decision == DECISION_ESCALATE:
        risk = 100
    elif decision == DECISION_BLOCK:
        risk = max((f["risk"] for f in findings if f["outcome"] == DECISION_BLOCK), default=90)
    elif findings:
        top = max(f["risk"] for f in findings)
        risk = min(84, top + 5 * (len(findings) - 1))
    else:
        risk = int(round(min(0.29, float(result.get("score") or 0.0)) * 100))

    if policy() == "binary":
        result["decision"] = decision
        if decision == DECISION_BLOCK:
            blocking = [r for r in actionable if _blocks(r, backed)]
            result["categories"] = sorted({r["category"] for r in blocking})
            if graded != DECISION_BLOCK:
                result["seller_message_sw"], result["seller_message_en"] = _block_messages(blocking)
            # The answer's reasons say what refused it: a store reads the BLOCK reasons to tell the
            # seller where it was found (PamoStore: "your photo" / "your title"). What the checks
            # graded stays in ``graded_level``.
            for r in blocking:
                if r.get("level") != DECISION_BLOCK:
                    r["graded_level"] = r.get("level")
                    r["level"] = DECISION_BLOCK
        elif decision == DECISION_ALLOW:
            result["categories"] = []
            sw = get_lexicon().seller_messages
            result["seller_message_sw"] = sw.get(DECISION_ALLOW, result.get("seller_message_sw", ""))
            result["seller_message_en"] = _EN_MESSAGES[DECISION_ALLOW]

    result["risk_score"] = int(risk)
    result["risk_level"] = level_of(int(risk))
    result["suspicious"] = result["decision"] == DECISION_ALLOW and bool(findings)
    result["findings"] = findings
    return result


def explain(result: Dict[str, Any]) -> Optional[str]:
    """One sentence for the dashboard's case header."""
    findings = result.get("findings") or []
    if result.get("decision") == DECISION_ESCALATE:
        return "Child-safety signal: hidden and sent to the safety lead."
    if result.get("decision") == DECISION_BLOCK and findings:
        return f"Refused: {findings[0]['label'].lower()}."
    if findings:
        return f"Allowed but suspicious: {findings[0]['label'].lower()}."
    return None
