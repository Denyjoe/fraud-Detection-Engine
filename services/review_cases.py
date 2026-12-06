"""Moderation cases: every ``POST /moderate`` answer, kept for the Moderation Console.

One row per check, with what a reviewer needs to judge it: the listing's words, the store's
names for the seller and listing, the reasons and per-file scores, and small JPEG thumbnails.

Every case also keeps its risk rating (services/risk_policy.py): ``risk_score`` 0-100,
``risk_level``, ``suspicious`` (allowed, but with findings) and the ``findings`` explained, and
what the checks graded before the store policy (``engine_decision``). The dashboard's charts,
seller ratings and reports are built from these (:func:`analytics`, :func:`report_rows`).

Under the binary policy (PamoStore) every case is ``auto``: nothing waits for a person.

Status:
    auto        ALLOW or BLOCK that nobody needs to look at (the decision is final).
    open        waiting for a person: REVIEW, ESCALATE, or a check the caller asked to have
                reviewed (``needs_review``: PamoStore sends every logo and cover).
    approved /  decided in the console. The store collects decisions with its API key
    refused     (``GET /api/v1/review/decisions``) and acknowledges each one, so ``delivery``
                moves from ``waiting`` to ``applied`` (or ``stale`` / ``not_waiting`` /
                ``unknown`` when the store's listing changed meanwhile).
    superseded  a newer check of the same listing (and media role) replaced it.

Thumbnails are never kept for ESCALATE (a child-safety signal): those images go only to the
safety lead, by the store's own procedure.
"""

import io
import json
import logging
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image

from config.settings import DECISION_ALLOW, DECISION_BLOCK, DECISION_ESCALATE, DEFAULT_DB_FILE
from database.db import get_db_connection
from services import risk_policy
from services.moderation_layer1 import MediaFile

logger = logging.getLogger(__name__)

THUMB_SIDE = 360
VERDICTS = ("approve", "refuse")
OUTCOMES = ("applied", "stale", "not_waiting", "unknown")

SCHEMA = """
CREATE TABLE IF NOT EXISTS moderation_cases (
    id            INTEGER PRIMARY KEY,
    listing_id    TEXT NOT NULL,
    seller_id     TEXT NOT NULL,
    seller_name   TEXT,
    media_role    TEXT NOT NULL,
    title         TEXT NOT NULL,
    description   TEXT NOT NULL,
    category      TEXT,
    price_tzs     REAL,
    decision      TEXT NOT NULL,
    score         REAL,
    categories    TEXT NOT NULL,
    reasons       TEXT NOT NULL,
    files         TEXT NOT NULL,
    processing_ms INTEGER,
    needs_review  INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL,
    decided_by    TEXT,
    decided_at    TEXT,
    note          TEXT,
    delivery      TEXT,
    delivered_at  TEXT,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cases_status ON moderation_cases(status, id);
CREATE INDEX IF NOT EXISTS idx_cases_listing ON moderation_cases(listing_id, media_role);
CREATE INDEX IF NOT EXISTS idx_cases_delivery ON moderation_cases(delivery);
CREATE INDEX IF NOT EXISTS idx_cases_created ON moderation_cases(created_at);
CREATE TABLE IF NOT EXISTS case_thumbnails (
    case_id   INTEGER NOT NULL,
    position  INTEGER NOT NULL,
    name      TEXT NOT NULL,
    jpeg      BLOB NOT NULL,
    PRIMARY KEY (case_id, position)
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# Added with the risk rating; an older database gains them on start.
RISK_COLUMNS = {
    "engine_decision": "TEXT",
    "risk_score": "INTEGER",
    "risk_level": "TEXT",
    "suspicious": "INTEGER NOT NULL DEFAULT 0",
    "findings": "TEXT NOT NULL DEFAULT '[]'",
}


def init_cases(db_path: str = DEFAULT_DB_FILE) -> None:
    """Create the case tables (idempotent), adding the risk columns to an older one."""
    with get_db_connection(db_path) as conn:
        conn.executescript(SCHEMA)
        have = {r["name"] for r in conn.execute("PRAGMA table_info(moderation_cases)")}
        for name, kind in RISK_COLUMNS.items():
            if name not in have:
                conn.execute(f"ALTER TABLE moderation_cases ADD COLUMN {name} {kind}")
        if risk_policy.policy() == "binary":
            # Checks kept before every new check replaced the older ones of its listing.
            conn.execute("""UPDATE moderation_cases SET status = 'superseded'
                             WHERE status IN ('open', 'auto') AND EXISTS (
                                 SELECT 1 FROM moderation_cases n WHERE n.listing_id = moderation_cases.listing_id
                                    AND n.media_role = moderation_cases.media_role AND n.id > moderation_cases.id)""")


def _thumbnail(data: bytes) -> Optional[bytes]:
    """A small JPEG of an image, or None when it cannot be read."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            img = img.convert("RGB")
            img.thumbnail((THUMB_SIDE, THUMB_SIDE))
            out = io.BytesIO()
            img.save(out, format="JPEG", quality=80)
            return out.getvalue()
    except Exception:  # noqa: BLE001 - an unreadable upload simply has no thumbnail
        return None


def _file_summary(report: Dict[str, Any]) -> Dict[str, Any]:
    """The per-file scores a reviewer reads (never OCR text of an ESCALATE case)."""
    keep = ("filename", "type", "nsfw_probability", "nudenet_score", "nudenet_labels", "top_contraband",
            "top_contraband_probability", "top_visual_label", "top_visual_probability", "claimed_probability",
            "mismatch_score", "mismatch_detail", "non_product_probability", "ocr_text", "error")
    return {k: report.get(k) for k in keep if report.get(k) not in (None, "", [])}


def record_case(
    result: Dict[str, Any],
    *,
    listing_id: str,
    seller_id: str,
    seller_name: Optional[str],
    media_role: str,
    title: str,
    description: str,
    category: Optional[str],
    price_tzs: Optional[float],
    files: Sequence[MediaFile],
    needs_review: bool,
    db_path: str = DEFAULT_DB_FILE,
) -> None:
    """Keep one check as a case. Older open cases of the same listing and role are superseded."""
    case_id = result.get("audit_log_id")
    if not isinstance(case_id, int):
        return
    decision = result["decision"]
    escalated = decision == DECISION_ESCALATE
    binary = result.get("policy") == "binary"
    open_case = not binary and (decision not in (DECISION_ALLOW, DECISION_BLOCK) or (needs_review and decision == DECISION_ALLOW))
    reports = (result.get("details") or result).get("media") or []
    summaries = [_file_summary(r) for r in reports]
    if escalated:
        summaries = [{"filename": s.get("filename"), "type": s.get("type")} for s in summaries]
    with get_db_connection(db_path) as conn:
        # A BLOCK is refused by the store, so the listing did not change: it replaces nothing.
        # Under the binary policy nothing is open for a person, and a newer check (the store's
        # tick settling a listing held under the earlier rules) is the listing's state now.
        if decision != DECISION_BLOCK or binary:
            # Under the binary policy every earlier check of the listing is history (the dashboard's
            # list shows each upload's latest check; charts and reports still count every check).
            conn.execute(
                f"""UPDATE moderation_cases SET status = 'superseded'
                    WHERE listing_id = ? AND media_role = ? AND status IN ({"'open', 'auto'" if binary else "'open'"})""",
                (listing_id, media_role),
            )
        conn.execute(
            """INSERT OR REPLACE INTO moderation_cases
               (id, listing_id, seller_id, seller_name, media_role, title, description, category, price_tzs,
                decision, score, categories, reasons, files, processing_ms, needs_review, status, created_at,
                engine_decision, risk_score, risk_level, suspicious, findings)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (case_id, listing_id, seller_id, seller_name, media_role, title, description, category, price_tzs,
             decision, result.get("score"), json.dumps(result.get("categories") or []),
             json.dumps([] if escalated else (result.get("reasons") or [])), json.dumps(summaries),
             result.get("processing_ms"), int(needs_review), "open" if open_case else "auto", _now(),
             result.get("engine_decision", decision), result.get("risk_score"), result.get("risk_level"),
             int(bool(result.get("suspicious"))), json.dumps([] if escalated else (result.get("findings") or []))),
        )
        if not escalated:
            for position, media in enumerate(files):
                if media.kind != "image":
                    continue
                thumb = _thumbnail(media.data)
                if thumb is not None:
                    conn.execute("INSERT OR REPLACE INTO case_thumbnails (case_id, position, name, jpeg) VALUES (?, ?, ?, ?)",
                                 (case_id, position, media.filename, thumb))


def _risk_of(out: Dict[str, Any]) -> int:
    """A case's 0-100 risk; cases kept before the rating existed get one from their decision."""
    if out.get("risk_score") is not None:
        return int(out["risk_score"])
    return {DECISION_ESCALATE: 100, DECISION_BLOCK: 90, "REVIEW": 55}.get(
        out.get("decision"), int(round(min(0.29, float(out.get("score") or 0.0)) * 100)))


def _row(row: Any, thumbs: List[int]) -> Dict[str, Any]:
    out = dict(row)
    for key in ("categories", "reasons", "files", "findings"):
        out[key] = json.loads(out.get(key) or "[]")
    out["needs_review"] = bool(out["needs_review"])
    out["suspicious"] = bool(out.get("suspicious")) or (out["decision"] == "REVIEW")
    out["risk_score"] = _risk_of(out)
    out["risk_level"] = out.get("risk_level") or risk_policy.level_of(out["risk_score"])
    out["outcome"] = outcome_of(out)
    if not out["findings"] and out["decision"] != DECISION_ESCALATE:
        # An older case: explain it from its reasons.
        out["findings"] = sorted(
            (risk_policy._finding(r, DECISION_BLOCK if r.get("level") == DECISION_BLOCK else DECISION_ALLOW)
             for r in out["reasons"] if r.get("level") in ("REVIEW", DECISION_BLOCK)),
            key=lambda f: -f["risk"])
    out["thumbnails"] = thumbs
    return out


def outcome_of(case: Dict[str, Any]) -> str:
    """``allowed`` / ``suspicious`` / ``blocked`` / ``escalated``: what the dashboard groups by."""
    if case["decision"] == DECISION_ESCALATE:
        return "escalated"
    if case["decision"] == DECISION_BLOCK or case.get("status") == "refused":
        return "blocked"
    if case.get("suspicious") or case["decision"] == "REVIEW":
        return "suspicious"
    return "allowed"


_OUTCOME_SQL = {
    "allowed": "decision = 'ALLOW' AND COALESCE(suspicious, 0) = 0",
    "suspicious": "((decision = 'ALLOW' AND suspicious = 1) OR decision = 'REVIEW')",
    "blocked": "decision = 'BLOCK'",
    "escalated": "decision = 'ESCALATE'",
}


def list_cases(*, view: str = "open", decision: Optional[str] = None, role: Optional[str] = None,
               q: Optional[str] = None, limit: int = 100, before: Optional[int] = None, after: Optional[int] = None,
               outcome: Optional[str] = None, seller: Optional[str] = None, min_risk: Optional[int] = None,
               current: bool = False, db_path: str = DEFAULT_DB_FILE) -> List[Dict[str, Any]]:
    """Cases for the console. ``view``: ``open`` (oldest first, ESCALATE first), ``decided``, ``all``.

    ``outcome`` (allowed / suspicious / blocked / escalated), ``seller`` (a seller id) and
    ``min_risk`` narrow the list further.
    """
    where, args = [], []
    if current:
        where.append("status != 'superseded'")
    if outcome in _OUTCOME_SQL:
        where.append(_OUTCOME_SQL[outcome])
    if seller:
        where.append("seller_id = ?")
        args.append(seller)
    if min_risk is not None:
        where.append("COALESCE(risk_score, CASE decision WHEN 'ESCALATE' THEN 100 WHEN 'BLOCK' THEN 90 WHEN 'REVIEW' THEN 55 ELSE 0 END) >= ?")
        args.append(int(min_risk))
    if view == "open":
        where.append("status = 'open'")
    elif view == "decided":
        where.append("status IN ('approved', 'refused')")
    if decision:
        where.append("decision = ?")
        args.append(decision)
    if role:
        where.append("media_role = ?")
        args.append(role)
    if q:
        where.append("(title LIKE ? OR description LIKE ? OR seller_name LIKE ? OR listing_id LIKE ? OR seller_id LIKE ?)")
        args.extend([f"%{q}%"] * 5)
    if before:
        where.append("id < ?")
        args.append(before)
    if after:  # the dashboard's live Activity: only what arrived since the newest row it shows
        where.append("id > ?")
        args.append(after)
    order = ("CASE decision WHEN 'ESCALATE' THEN 0 ELSE 1 END, id" if view == "open"
             else "COALESCE(decided_at, created_at) DESC, id DESC" if view == "decided" else "id DESC")
    sql = f"SELECT * FROM moderation_cases {'WHERE ' + ' AND '.join(where) if where else ''} ORDER BY {order} LIMIT ?"
    args.append(max(1, min(int(limit), 500)))
    with get_db_connection(db_path) as conn:
        rows = conn.execute(sql, args).fetchall()
        ids = [r["id"] for r in rows]
        thumbs: Dict[int, List[int]] = {i: [] for i in ids}
        if ids:
            marks = ",".join("?" * len(ids))
            for t in conn.execute(f"SELECT case_id, position FROM case_thumbnails WHERE case_id IN ({marks}) ORDER BY position", ids):
                thumbs[t["case_id"]].append(t["position"])
    return [_row(r, thumbs[r["id"]]) for r in rows]


def get_case(case_id: int, db_path: str = DEFAULT_DB_FILE) -> Optional[Dict[str, Any]]:
    with get_db_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM moderation_cases WHERE id = ?", (case_id,)).fetchone()
        if row is None:
            return None
        thumbs = [t["position"] for t in conn.execute("SELECT position FROM case_thumbnails WHERE case_id = ? ORDER BY position", (case_id,))]
    return _row(row, thumbs)


def get_thumbnail(case_id: int, position: int, db_path: str = DEFAULT_DB_FILE) -> Optional[bytes]:
    with get_db_connection(db_path) as conn:
        row = conn.execute("SELECT jpeg FROM case_thumbnails WHERE case_id = ? AND position = ?", (case_id, position)).fetchone()
    return None if row is None else bytes(row["jpeg"])


class CaseError(Exception):
    """A decision that cannot be made: ``not_found`` or ``not_open`` (code in ``args[0]``)."""


def decide(case_id: int, verdict: str, by: str, note: str = "", db_path: str = DEFAULT_DB_FILE) -> Dict[str, Any]:
    """Approve or refuse an open case; the store collects it next (delivery = waiting)."""
    if verdict not in VERDICTS:
        raise ValueError("verdict")
    with get_db_connection(db_path) as conn:
        row = conn.execute("SELECT status FROM moderation_cases WHERE id = ?", (case_id,)).fetchone()
        if row is None:
            raise CaseError("not_found")
        if row["status"] != "open":
            raise CaseError("not_open")
        conn.execute(
            """UPDATE moderation_cases SET status = ?, decided_by = ?, decided_at = ?, note = ?, delivery = 'waiting'
                WHERE id = ? AND status = 'open'""",
            ("approved" if verdict == "approve" else "refused", by[:120], _now(), note[:500], case_id),
        )
    case = get_case(case_id, db_path)
    assert case is not None
    return case


def pending_decisions(limit: int = 100, db_path: str = DEFAULT_DB_FILE) -> List[Dict[str, Any]]:
    """Decisions the store has not acknowledged yet, oldest first."""
    with get_db_connection(db_path) as conn:
        rows = conn.execute(
            """SELECT id, listing_id, seller_id, media_role, status, decided_by, decided_at, note, files
                 FROM moderation_cases WHERE delivery = 'waiting' ORDER BY decided_at, id LIMIT ?""",
            (max(1, min(limit, 500)),),
        ).fetchall()
    return [{
        "case_id": r["id"],
        "listing_id": r["listing_id"],
        "seller_id": r["seller_id"],
        "media_role": r["media_role"],
        "verdict": "approve" if r["status"] == "approved" else "refuse",
        "decided_by": r["decided_by"],
        "decided_at": r["decided_at"],
        "note": r["note"] or "",
        "files": [f.get("filename") for f in json.loads(r["files"] or "[]") if f.get("filename")],
    } for r in rows]


def acknowledge(case_id: int, outcome: str, db_path: str = DEFAULT_DB_FILE) -> bool:
    """The store's word on a decision it collected. False when there was nothing to acknowledge."""
    if outcome not in OUTCOMES:
        raise ValueError("outcome")
    with get_db_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE moderation_cases SET delivery = ?, delivered_at = ? WHERE id = ? AND delivery = 'waiting'",
            (outcome, _now(), case_id),
        )
        return cur.rowcount > 0


def summary(db_path: str = DEFAULT_DB_FILE) -> Dict[str, Any]:
    """Counts for the console's header."""
    with get_db_connection(db_path) as conn:
        open_ = {r["decision"]: r["n"] for r in conn.execute(
            "SELECT decision, count(*) AS n FROM moderation_cases WHERE status = 'open' GROUP BY decision")}
        today = {r["decision"]: r["n"] for r in conn.execute(
            "SELECT decision, count(*) AS n FROM moderation_cases WHERE created_at >= date('now') GROUP BY decision")}
        waiting = conn.execute("SELECT count(*) AS n FROM moderation_cases WHERE delivery = 'waiting'").fetchone()["n"]
        speed = conn.execute(
            "SELECT avg(processing_ms) AS ms FROM (SELECT processing_ms FROM moderation_cases ORDER BY id DESC LIMIT 50)").fetchone()["ms"]
    return {
        "open": sum(open_.values()),
        "open_by_decision": open_,
        "today": today,
        "delivery_waiting": waiting,
        "avg_processing_ms": round(speed) if speed is not None else None,
    }


# ---------------------------------------------------------------------------
# Analytics, seller ratings and reports (the fraud dashboard)
# ---------------------------------------------------------------------------
def _range(start: Optional[str], end: Optional[str], days: int) -> tuple:
    """``(first day, last day)`` as dates; the last ``days`` days when no range is given."""
    today = datetime.now(timezone.utc).date()
    last = date.fromisoformat(end) if end else today
    first = date.fromisoformat(start) if start else last - timedelta(days=max(1, days) - 1)
    if first > last:
        first, last = last, first
    return first, last


def _cases_between(first: date, last: date, db_path: str) -> List[Dict[str, Any]]:
    with get_db_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM moderation_cases WHERE created_at >= ? AND created_at < ? ORDER BY id",
            (first.isoformat(), (last + timedelta(days=1)).isoformat()),
        ).fetchall()
    return [_row(r, []) for r in rows]


SELLER_TIERS = (("trusted", 0), ("watch", 30), ("high_risk", 60), ("critical", 85))


def rate_seller(cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    """A seller's 0-100 risk rating from their checks, with the reasons in words.

    Refusals weigh most (a seller who tried to post drugs once is a risk however many clean
    listings follow); suspicious listings add up; the share of clean listings brings it down.
    """
    n = len(cases)
    blocked = [c for c in cases if c["outcome"] in ("blocked", "escalated")]
    suspicious = [c for c in cases if c["outcome"] == "suspicious"]
    worst = max((c["risk_score"] for c in cases), default=0)
    share_bad = (len(blocked) + 0.5 * len(suspicious)) / n if n else 0.0
    score = 0.0
    if blocked:
        score = max(score, 70 + 8 * (len(blocked) - 1))
    if suspicious:
        score = max(score, 0.6 * max(c["risk_score"] for c in suspicious) + 6 * (len(suspicious) - 1))
    score = max(score, 100 * share_bad * 0.8)
    if any(c["outcome"] == "escalated" for c in cases):
        score = 100
    score = int(round(min(100, score)))
    tier = "trusted"
    for name, floor in SELLER_TIERS:
        if score >= floor:
            tier = name
    found = Counter(label for c in blocked + suspicious for label in {f["label"] for f in c["findings"]})
    why = []
    if blocked:
        why.append(f"{len(blocked)} of {n} uploads refused")
    if suspicious:
        why.append(f"{len(suspicious)} allowed but suspicious")
    if found:
        why.append("; ".join(f"{label.lower()} ×{k}" for label, k in found.most_common(3)))
    if not why:
        why.append(f"all {n} uploads clean")
    return {"score": score, "tier": tier, "worst_case_risk": worst, "explanation": ". ".join(why[:2]) + (f" ({why[2]})" if len(why) > 2 else "")}


def _sellers(cases: List[Dict[str, Any]], limit: int = 50) -> List[Dict[str, Any]]:
    by: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in cases:
        by[c["seller_id"]].append(c)
    out = []
    for seller_id, mine in by.items():
        rating = rate_seller(mine)
        out.append({
            "seller_id": seller_id,
            "seller_name": next((c["seller_name"] for c in reversed(mine) if c.get("seller_name")), None),
            "checks": len(mine),
            "allowed": sum(1 for c in mine if c["outcome"] == "allowed"),
            "suspicious": sum(1 for c in mine if c["outcome"] == "suspicious"),
            "blocked": sum(1 for c in mine if c["outcome"] in ("blocked", "escalated")),
            "last_seen": mine[-1]["created_at"],
            **rating,
        })
    out.sort(key=lambda s: (-s["score"], -s["checks"]))
    return out[:limit]


def analytics(start: Optional[str] = None, end: Optional[str] = None, days: int = 14,
              db_path: str = DEFAULT_DB_FILE) -> Dict[str, Any]:
    """Everything the dashboard charts for a period: totals, a daily series, why listings were
    refused or marked, the risk spread, and the riskiest sellers."""
    first, last = _range(start, end, days)
    cases = _cases_between(first, last, db_path)
    counts = Counter(c["outcome"] for c in cases)
    total = len(cases)
    series = {(first + timedelta(days=i)).isoformat(): Counter() for i in range((last - first).days + 1)}
    for c in cases:
        day = c["created_at"][:10]
        if day in series:
            series[day][c["outcome"]] += 1
    blocked_by, flagged_by, found_in = Counter(), Counter(), Counter()
    for c in cases:
        # Counted once per upload: a pistol photo and "risasi" in its text are one refusal.
        if c["outcome"] == "blocked":
            blocked_by.update({f["label"] for f in c["findings"] if f.get("outcome") == DECISION_BLOCK})
            found_in.update({f.get("found_in", "listing") for f in c["findings"] if f.get("outcome") == DECISION_BLOCK})
        elif c["outcome"] == "suspicious":
            flagged_by.update({f["label"] for f in c["findings"]})
    levels = Counter(risk_policy.level_of(c["risk_score"]) for c in cases)
    ms = [c["processing_ms"] for c in cases if c.get("processing_ms") is not None]
    return {
        "from": first.isoformat(),
        "to": last.isoformat(),
        "totals": {
            "checks": total,
            "allowed": counts["allowed"],
            "suspicious": counts["suspicious"],
            "blocked": counts["blocked"],
            "escalated": counts["escalated"],
            "block_rate": round(100 * (counts["blocked"] + counts["escalated"]) / total, 1) if total else 0.0,
            "suspicious_rate": round(100 * counts["suspicious"] / total, 1) if total else 0.0,
            "avg_risk": round(sum(c["risk_score"] for c in cases) / total, 1) if total else 0.0,
            "avg_ms": round(sum(ms) / len(ms)) if ms else None,
            "sellers": len({c["seller_id"] for c in cases}),
        },
        "series": [{"day": d, "allowed": v["allowed"], "suspicious": v["suspicious"],
                    "blocked": v["blocked"] + v["escalated"]} for d, v in series.items()],
        "blocked_by": [{"label": k, "count": v} for k, v in blocked_by.most_common()],
        "flagged_by": [{"label": k, "count": v} for k, v in flagged_by.most_common()],
        "found_in": dict(found_in),
        "risk_levels": {name: levels.get(name, 0) for name, _ in risk_policy.LEVELS},
        "sellers": _sellers(cases, limit=10),
    }


def sellers(start: Optional[str] = None, end: Optional[str] = None, days: int = 90,
            db_path: str = DEFAULT_DB_FILE) -> List[Dict[str, Any]]:
    """Every seller seen in the period, riskiest first."""
    first, last = _range(start, end, days)
    return _sellers(_cases_between(first, last, db_path), limit=500)


def report_rows(start: Optional[str] = None, end: Optional[str] = None, days: int = 30,
                db_path: str = DEFAULT_DB_FILE) -> List[Dict[str, Any]]:
    """One flat row per check in the period, for the CSV report."""
    first, last = _range(start, end, days)
    rows = []
    for c in _cases_between(first, last, db_path):
        top = c["findings"][0] if c["findings"] else {}
        rows.append({
            "case_id": c["id"],
            "checked_at": c["created_at"],
            "outcome": c["outcome"],
            "risk_score": c["risk_score"],
            "risk_level": c["risk_level"],
            "seller_id": c["seller_id"],
            "seller_name": c.get("seller_name") or "",
            "listing_id": c["listing_id"],
            "kind": c["media_role"],
            "title": c["title"],
            "category": c.get("category") or "",
            "price_tzs": c.get("price_tzs") or "",
            "main_finding": top.get("label", ""),
            "explanation": top.get("detail", ""),
            "all_findings": "; ".join(f["label"] for f in c["findings"]),
            "photos": len(c["files"]),
            "processing_ms": c.get("processing_ms") or "",
        })
    return rows
