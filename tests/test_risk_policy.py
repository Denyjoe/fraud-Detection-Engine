"""The allow-or-refuse policy (services/risk_policy.py), drug slang, and the fraud dashboard's
analytics, seller ratings and reports (api/admin.py)."""

import csv
import io
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from config.settings import CONFIG
from main import app
from services import risk_policy

ASSETS = Path(__file__).resolve().parent / "assets"


@pytest.fixture(autouse=True)
def binary(monkeypatch) -> None:
    monkeypatch.setitem(CONFIG["decision"], "policy", "binary")


@pytest.fixture()
def client(monkeypatch) -> Iterator[TestClient]:
    monkeypatch.delenv("MODERATION_ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("MODERATION_REQUIRE_API_KEY", raising=False)
    monkeypatch.delenv("MODERATION_API_KEY", raising=False)
    with TestClient(app, client=("127.0.0.1", 50000)) as c:
        yield c


def _result(decision: str, *reasons: dict, score: float = 0.5) -> dict:
    return {"decision": decision, "score": score, "categories": sorted({r["category"] for r in reasons}),
            "reasons": list(reasons), "seller_message_sw": "", "seller_message_en": ""}


def _reason(category: str, level: str = "REVIEW", source: str = "text", score: float = 0.6, **kw) -> dict:
    return {"category": category, "level": level, "source": source, "score": score, "detail": f"{category} found", **kw}


# ── the policy itself ────────────────────────────────────────────────────────

@pytest.mark.parametrize("reason", [
    _reason("DRUGS"),                                       # review-tier drug word (tramadol)
    _reason("SEXUAL", source="image", file="p.jpg"),       # weaker nudity in a photo
    _reason("WEAPONS", source="image", file="p.jpg"),      # contraband photo between 0.50 and 0.75
    _reason("WILDLIFE", source="ocr", file="p.jpg"),
    _reason("UNREADABLE_FILE", source="file"),
])
def test_prohibited_review_evidence_is_refused(reason: dict) -> None:
    out = risk_policy.apply(_result("REVIEW", reason))
    assert out["decision"] == "BLOCK" and out["engine_decision"] == "REVIEW"
    assert out["categories"] == [reason["category"]]
    assert out["risk_level"] == "critical" and out["risk_score"] >= 85
    assert out["suspicious"] is False and out["findings"][0]["outcome"] == "BLOCK"
    assert out["seller_message_en"] and out["seller_message_sw"]
    # The reason that refused it reads BLOCK (the store tells the seller where it was found from it).
    refusing = [r for r in out["reasons"] if r["category"] == reason["category"]]
    assert refusing[0]["level"] == "BLOCK" and refusing[0]["graded_level"] == "REVIEW"


@pytest.mark.parametrize("reason", [
    _reason("OFF_PLATFORM_CONTACT"),
    _reason("IMAGE_TEXT_MISMATCH", source="image", score=0.9, file="p.jpg"),
    _reason("NON_PRODUCT_IMAGE", source="image", file="p.jpg"),
    _reason("SCAM"),
    _reason("STOLEN_GOODS"),
    _reason("DRUGS", source="text_ml"),                    # the text model alone never refuses
    _reason("COMBINED", source="fusion"),
])
def test_other_review_evidence_is_allowed_but_marked(reason: dict) -> None:
    out = risk_policy.apply(_result("REVIEW", reason))
    assert out["decision"] == "ALLOW" and out["categories"] == []
    assert out["suspicious"] is True and 30 <= out["risk_score"] < 85
    finding = out["findings"][0]
    assert finding["outcome"] == "ALLOW" and finding["label"] and finding["why"] and finding["action"]


def test_a_clear_mismatch_rates_high() -> None:
    out = risk_policy.apply(_result("REVIEW", _reason("IMAGE_TEXT_MISMATCH", source="image", score=0.95, file="p.jpg")))
    assert out["risk_level"] == "high"


def test_several_findings_add_up_but_stay_below_critical() -> None:
    out = risk_policy.apply(_result("REVIEW", _reason("OFF_PLATFORM_CONTACT", score=1.0),
                                    _reason("SCAM", score=1.0), _reason("IMAGE_TEXT_MISMATCH", source="image", score=1.0)))
    assert out["decision"] == "ALLOW" and out["risk_score"] == 84


def test_clean_listing_is_low_risk() -> None:
    out = risk_policy.apply(_result("ALLOW", score=0.05))
    assert out["decision"] == "ALLOW" and out["suspicious"] is False and out["risk_score"] == 5 and out["findings"] == []


def test_escalation_stays_an_escalation() -> None:
    out = risk_policy.apply(_result("ESCALATE", _reason("CHILD_SAFETY", level="ESCALATE", source="child_safety")))
    assert out["decision"] == "ESCALATE" and out["risk_score"] == 100


def test_unchecked_media_asks_for_a_retry() -> None:
    out = risk_policy.apply(_result("REVIEW", _reason("MEDIA_NOT_CHECKED", source="file")))
    assert out["retry"] is True


def test_tiered_policy_keeps_the_four_outcomes(monkeypatch) -> None:
    monkeypatch.setitem(CONFIG["decision"], "policy", "tiered")
    out = risk_policy.apply(_result("REVIEW", _reason("DRUGS")))
    assert out["decision"] == "REVIEW" and out["retry"] is False


def test_unchecked_media_is_a_503(client: TestClient, monkeypatch) -> None:
    from services import moderation_layer1
    real = moderation_layer1.ContentModerationLayer1.moderate

    def unchecked(self, *a, **kw):
        out = real(self, *a, **kw)
        out.update(decision="REVIEW", reasons=[_reason("MEDIA_NOT_CHECKED", source="file")])
        return out
    monkeypatch.setattr(moderation_layer1.ContentModerationLayer1, "moderate", unchecked)
    assert client.post("/moderate", data={"title": "Gauni"}).status_code == 503


# ── drug slang and illegal photos, end to end ────────────────────────────────

@pytest.mark.parametrize("title, description", [
    ("Bangi kali", "Mzigo mpya wa Arusha"),
    ("Natural herb", "m@r1juana safi, tuma meseji"),
    ("Majani ya kuvuta", "K.u.s.h ya ukweli"),
    ("Mihadarati", ""),
    ("Cookies", "weed cookies za kupumzika"),
    ("Mirungi fresh", "kutoka Meru"),
])
def test_drug_slang_is_refused(client: TestClient, title: str, description: str) -> None:
    body = client.post("/moderate", data={"title": title, "description": description}).json()
    assert body["decision"] == "BLOCK" and "DRUGS" in body["categories"], body["reasons"]
    assert body["seller_message_sw"] and body["seller_message_en"]


@pytest.mark.parametrize("title", ["Mary Jane shoes", "Waya wa shaba", "Unga wa sembe 5kg", "Majani ya chai Lipton"])
def test_ordinary_words_are_not_slang(client: TestClient, title: str) -> None:
    assert client.post("/moderate", data={"title": title}).json()["decision"] == "ALLOW"


@pytest.mark.parametrize("photo, category", [("cannabis.jpg", "DRUGS"), ("pistol.jpg", "WEAPONS"), ("ivory_tusks.jpg", "WILDLIFE")])
def test_photo_of_illegal_goods_is_refused(client: TestClient, photo: str, category: str) -> None:
    files = [("files", (photo, (ASSETS / photo).read_bytes(), "image/jpeg"))]
    body = client.post("/moderate", data={"title": "Bidhaa nzuri"}, files=files).json()
    assert body["decision"] == "BLOCK" and category in body["categories"]


# ── the dashboard's analytics, seller ratings and reports ───────────────────

def _post(client: TestClient, seller: str, title: str, description: str = "") -> dict:
    res = client.post("/moderate", data={"title": title, "description": description, "listing_id": f"pr_{abs(hash(title + seller))}",
                                         "seller_id": seller, "seller_name": f"Shop {seller}"})
    assert res.status_code == 200
    return res.json()


def test_analytics_sellers_and_reports(client: TestClient) -> None:
    _post(client, "sh_BAD", "Bangi kali")
    _post(client, "sh_BAD", "Gauni la kitenge", "Pamba safi")
    _post(client, "sh_ODD", "Gauni", "Nicheki WhatsApp 0712 345 678")
    _post(client, "sh_OK", "Raba za Nike", "Size 42")

    a = client.get("/admin/api/analytics?days=1").json()
    t = a["totals"]
    assert t["checks"] >= 4 and t["blocked"] >= 1 and t["suspicious"] >= 1 and t["allowed"] >= 2
    assert any(r["label"] == "Illegal drugs" for r in a["blocked_by"])
    assert any(r["label"] == "Pushes buyers off the platform" for r in a["flagged_by"])
    assert sum(d["allowed"] + d["suspicious"] + d["blocked"] for d in a["series"]) == t["checks"]

    sellers = {s["seller_id"]: s for s in client.get("/admin/api/sellers?days=1").json()["sellers"]}
    assert sellers["sh_BAD"]["score"] >= 70 and sellers["sh_BAD"]["tier"] in ("high_risk", "critical")
    assert "refused" in sellers["sh_BAD"]["explanation"]
    assert sellers["sh_ODD"]["tier"] in ("watch", "high_risk") and sellers["sh_OK"]["tier"] == "trusted"

    suspicious = client.get("/admin/api/cases?view=all&outcome=suspicious").json()["cases"]
    assert suspicious and all(c["outcome"] == "suspicious" for c in suspicious)
    assert client.get("/admin/api/cases?view=all&min_risk=85").json()["cases"][0]["risk_score"] >= 85

    report = client.get("/admin/api/report?days=1").json()
    assert report["prepared_by"] == "security admin"
    assert {c["outcome"] for c in report["notable"]} >= {"blocked", "suspicious"}

    res = client.get("/admin/api/report.csv?days=1")
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(res.text.lstrip("﻿"))))
    assert len(rows) >= 4 and {"outcome", "risk_score", "main_finding", "explanation"} <= set(rows[0])


def test_csv_cannot_carry_a_formula(client: TestClient) -> None:
    _post(client, "sh_CSV", "=HYPERLINK(\"http://x\")")
    text = client.get("/admin/api/report.csv?days=1").text
    assert "'=HYPERLINK" in text


def test_report_dates_are_checked(client: TestClient) -> None:
    assert client.get("/admin/api/analytics?start=yesterday").status_code == 422


@pytest.mark.parametrize("title, description", [("Gun", ""), ("gun", "bei poa"), ("Weed", "")])
def test_an_ambiguous_word_the_model_is_sure_of_is_refused(client: TestClient, title: str, description: str) -> None:
    """'gun' alone is weak (glue gun, toy gun); with the text model 90%+ sure it is a weapon, it is refused."""
    body = client.post("/moderate", data={"title": title, "description": description}).json()
    assert body["decision"] == "BLOCK", body["reasons"]


@pytest.mark.parametrize("title, description", [
    ("Spray gun ya rangi", "Compressor"), ("Glue gun ya umeme 40W", "Gundi"), ("Toy gun ya watoto", "Plastiki"),
    ("Water gun ya watoto", ""), ("Weed killer", "dawa ya magugu shambani"), ("Powder ya mtoto", "Johnson's"),
    ("Joint ya bomba", "PVC"),
])
def test_harmless_uses_of_those_words_are_allowed(client: TestClient, title: str, description: str) -> None:
    body = client.post("/moderate", data={"title": title, "description": description}).json()
    assert body["decision"] == "ALLOW", body["reasons"]
