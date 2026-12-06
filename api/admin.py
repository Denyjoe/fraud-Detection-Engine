"""The fraud dashboard: ``/admin``, for the people who watch what sellers post.

Every check the store sends (``POST /moderate``) is a case here (services/review_cases.py):
the listing, the outcome, its 0-100 risk rating and findings explained, per-file scores and
thumbnails. The dashboard charts them (``/api/analytics``), rates each seller
(``/api/sellers``) and writes reports (``/api/report`` and ``/api/report.csv``).

Under the binary policy (PamoStore, config.json ``decision.policy``) nothing waits for a
person: listings are allowed or refused at once. Under the tiered policy, cases that need a
person (REVIEW, ESCALATE, ``needs_review``) are approved or refused here and the store collects
those decisions with its API key.

Sign-in is HTTP Basic, separate from the store's API key:

* ``MODERATION_ADMIN_PASSWORD`` (and ``MODERATION_ADMIN_USER``, default ``admin``) set: that
  login is required, from anywhere.
* Not set: the console opens only to this machine (127.0.0.1), as "security admin", for
  development. On a server (``MODERATION_REQUIRE_API_KEY=1``) it stays closed until a
  password is set: behind a reverse proxy every request looks local.

A decision is a POST that must carry ``X-Requested-With: console``: a page on another site
cannot add that header without a CORS preflight, which this server never grants.
"""

import csv
import hmac
import io
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from services import model_registry, review_cases, risk_policy
from services.child_safety import csam_matcher_configured

STATIC = Path(__file__).resolve().parent.parent / "static"
_basic = HTTPBasic(auto_error=False, realm="PamoStore moderation console")
_LOCAL = {"127.0.0.1", "::1", "localhost"}


def _truthy(name: str) -> bool:
    return os.getenv(name, "").lower() in ("1", "true", "yes")


def admin_user(request: Request, credentials: Optional[HTTPBasicCredentials] = Depends(_basic)) -> str:
    """The signed-in reviewer's name, or 401/403."""
    password = os.getenv("MODERATION_ADMIN_PASSWORD", "")
    user = os.getenv("MODERATION_ADMIN_USER", "admin")
    if password:
        ok = credentials is not None and hmac.compare_digest(credentials.username.encode(), user.encode()) \
            and hmac.compare_digest(credentials.password.encode(), password.encode())
        if not ok:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Sign in to the moderation console",
                                headers={"WWW-Authenticate": 'Basic realm="PamoStore moderation console"'})
        return user
    if _truthy("MODERATION_REQUIRE_API_KEY"):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Set MODERATION_ADMIN_PASSWORD to open the console on a server.")
    host = request.client.host if request.client else ""
    if host not in _LOCAL:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "The console is open only on this machine until MODERATION_ADMIN_PASSWORD is set.")
    return "security admin"


def _same_site(request: Request) -> None:
    if request.headers.get("x-requested-with") != "console":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Decisions are made from the console page.")


router = APIRouter(prefix="/admin", tags=["Moderation Console"], include_in_schema=False)


@router.get("")
@router.get("/")
def console_page(_: str = Depends(admin_user)) -> Response:
    """The console itself (static/admin.html), naming its script and stylesheet by version.

    The page is never cached, but a browser keeps /static files: without a version in their
    address, a dashboard updated on disk would run new HTML with an old script (new sidebar
    entries that open the wrong page) until somebody forced a reload.
    """
    html = (STATIC / "admin.html").read_text(encoding="utf-8")
    for name in ("admin.js", "admin.css"):
        version = int((STATIC / name).stat().st_mtime)
        html = html.replace(f'"/static/{name}"', f'"/static/{name}?v={version}"')
    return Response(content=html, media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store"})


@router.get("/api/me")
def me(user: str = Depends(admin_user)) -> Dict[str, Any]:
    return {"user": user}


_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _day(value: Optional[str]) -> Optional[str]:
    if value in (None, ""):
        return None
    if not _DAY.match(value):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "dates are YYYY-MM-DD")
    return value


@router.get("/api/summary")
def console_summary(_: str = Depends(admin_user)) -> Dict[str, Any]:
    """Queue counts, today's decisions, and the engine's own state."""
    return {
        **review_cases.summary(),
        "policy": risk_policy.policy(),
        "device": model_registry.get_device(),
        "models": model_registry.model_status(),
        "csam_hash_matching": "configured" if csam_matcher_configured() else "NOT_CONFIGURED",
    }


@router.get("/api/cases")
def cases(view: str = "open", decision: Optional[str] = None, role: Optional[str] = None, q: Optional[str] = None,
          limit: int = 100, before: Optional[int] = None, after: Optional[int] = None, outcome: Optional[str] = None,
          seller: Optional[str] = None, min_risk: Optional[int] = None, current: bool = False,
          _: str = Depends(admin_user)) -> Dict[str, Any]:
    if view not in ("open", "decided", "all"):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "view must be open, decided or all")
    if outcome not in (None, "", "allowed", "suspicious", "blocked", "escalated"):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "outcome must be allowed, suspicious, blocked or escalated")
    return {"cases": review_cases.list_cases(view=view, decision=decision or None, role=role or None,
                                             q=(q or "").strip()[:100] or None, limit=limit, before=before, after=after,
                                             outcome=outcome or None, seller=(seller or "").strip()[:100] or None,
                                             min_risk=min_risk, current=current)}


@router.get("/api/analytics")
def analytics(start: Optional[str] = None, end: Optional[str] = None, days: int = 14,
              _: str = Depends(admin_user)) -> Dict[str, Any]:
    """Totals, the daily series, why listings were refused or marked, risk spread, riskiest sellers."""
    return review_cases.analytics(_day(start), _day(end), max(1, min(days, 366)))


@router.get("/api/sellers")
def seller_ratings(start: Optional[str] = None, end: Optional[str] = None, days: int = 90,
                   _: str = Depends(admin_user)) -> Dict[str, Any]:
    """Every seller seen in the period with a 0-100 risk rating and why."""
    return {"sellers": review_cases.sellers(_day(start), _day(end), max(1, min(days, 366)))}


@router.get("/api/report")
def report(start: Optional[str] = None, end: Optional[str] = None, days: int = 30,
           user: str = Depends(admin_user)) -> Dict[str, Any]:
    """A period's report: the analytics, every seller's rating, and each refused or suspicious check."""
    a, b = _day(start), _day(end)
    span = max(1, min(days, 366))
    stats = review_cases.analytics(a, b, span)
    notable = [c for c in review_cases.report_rows(stats["from"], stats["to"], span)
               if c["outcome"] in ("blocked", "suspicious", "escalated")]
    return {**stats, "prepared_by": user, "all_sellers": review_cases.sellers(stats["from"], stats["to"], span),
            "notable": notable[-500:]}


@router.get("/api/report.csv")
def report_csv(start: Optional[str] = None, end: Optional[str] = None, days: int = 30,
               _: str = Depends(admin_user)) -> StreamingResponse:
    """Every check in the period, one row each, for a spreadsheet."""
    rows = review_cases.report_rows(_day(start), _day(end), max(1, min(days, 366)))
    out = io.StringIO()
    fields = list(rows[0].keys()) if rows else ["case_id"]
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        # A cell that starts with = + - @ is a formula to a spreadsheet: quote it as text.
        writer.writerow({k: ("'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@") else v) for k, v in row.items()})
    name = f"pamostore-moderation-{rows[0]['checked_at'][:10] if rows else 'empty'}.csv"
    return StreamingResponse(iter(["\ufeff" + out.getvalue()]), media_type="text/csv; charset=utf-8",
                             headers={"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})


@router.get("/api/cases/{case_id}")
def one_case(case_id: int, _: str = Depends(admin_user)) -> Dict[str, Any]:
    case = review_cases.get_case(case_id)
    if case is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such case")
    return case


@router.get("/api/cases/{case_id}/thumb/{position}.jpg")
def thumbnail(case_id: int, position: int, _: str = Depends(admin_user)) -> Response:
    data = review_cases.get_thumbnail(case_id, position)
    if data is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No thumbnail")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@router.post("/api/cases/{case_id}/decide")
def decide(case_id: int, payload: Dict[str, Any], request: Request, user: str = Depends(admin_user)) -> Dict[str, Any]:
    """``{"verdict": "approve" | "refuse", "note": "..."}``."""
    _same_site(request)
    verdict = str((payload or {}).get("verdict", ""))
    if verdict not in review_cases.VERDICTS:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "verdict must be approve or refuse")
    try:
        return review_cases.decide(case_id, verdict, user, str((payload or {}).get("note", "")))
    except review_cases.CaseError as exc:
        code = exc.args[0]
        raise HTTPException(status.HTTP_404_NOT_FOUND if code == "not_found" else status.HTTP_409_CONFLICT,
                            "No such case" if code == "not_found" else "This case was already decided or replaced by a newer check.")
