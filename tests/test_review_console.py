"""The Moderation Console (/admin) and the decision hand-off to the store."""

import io
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from main import app
from services import review_cases

ASSETS = Path(__file__).resolve().parent / "assets"
CONSOLE = {"X-Requested-With": "console"}


@pytest.fixture(autouse=True)
def tiered(monkeypatch) -> None:
    """These tests are about the review queue, which only the tiered policy has."""
    from config.settings import CONFIG
    monkeypatch.setitem(CONFIG["decision"], "policy", "tiered")


@pytest.fixture()
def client(monkeypatch) -> Iterator[TestClient]:
    """A client as seen from this machine, with no admin password (the development default)."""
    monkeypatch.delenv("MODERATION_ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("MODERATION_REQUIRE_API_KEY", raising=False)
    monkeypatch.delenv("MODERATION_API_KEY", raising=False)
    with TestClient(app, client=("127.0.0.1", 50000)) as c:
        yield c


def _png() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (400, 400), (75, 43, 216)).save(out, format="PNG")
    return out.getvalue()


def _moderate(client: TestClient, listing: str, title: str, description: str = "", **extra) -> dict:
    files = extra.pop("files", None)
    data = {"title": title, "description": description, "listing_id": listing, "seller_id": "sh_TEST",
            "seller_name": "Neema's Closet", **extra}
    res = client.post("/moderate", data=data, files=files)
    assert res.status_code == 200, res.text
    return res.json()


def _case(client: TestClient, case_id: int) -> dict:
    return client.get(f"/admin/api/cases/{case_id}").json()


def test_every_check_is_a_case_with_its_reasons(client: TestClient) -> None:
    held = _moderate(client, "pr_HELD", "Gauni la kitenge", "Nicheki WhatsApp 0712 345 678")
    allowed = _moderate(client, "pr_OK", "Gauni la kitenge", "Pamba safi")
    case = _case(client, held["audit_log_id"])
    assert case["decision"] == "REVIEW" and case["status"] == "open"
    assert case["seller_name"] == "Neema's Closet"
    assert case["reasons"][0]["category"] == "OFF_PLATFORM_CONTACT"
    assert _case(client, allowed["audit_log_id"])["status"] == "auto"
    open_ids = [c["id"] for c in client.get("/admin/api/cases?view=open").json()["cases"]]
    assert held["audit_log_id"] in open_ids and allowed["audit_log_id"] not in open_ids


def test_photos_become_thumbnails(client: TestClient) -> None:
    files = [("files", ("p1.jpg", (ASSETS / "kitenge_dress.jpg").read_bytes(), "image/jpeg"))]
    r = _moderate(client, "pr_PHOTO", "Kitenge wrap dress", "WhatsApp 0712345678", files=files)
    case = _case(client, r["audit_log_id"])
    assert case["thumbnails"] == [0]
    thumb = client.get(f"/admin/api/cases/{r['audit_log_id']}/thumb/0.jpg")
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"
    assert max(Image.open(io.BytesIO(thumb.content)).size) <= review_cases.THUMB_SIDE


def test_logo_sent_for_review_waits_even_when_allowed(client: TestClient) -> None:
    files = [("files", ("logo.png", _png(), "image/png"))]
    r = _moderate(client, "sh_LOGO", "Neema's Closet", media_role="logo", needs_review="true", files=files)
    assert r["decision"] == "ALLOW"
    case = _case(client, r["audit_log_id"])
    assert case["status"] == "open" and case["needs_review"] is True


def test_a_newer_check_supersedes_but_a_block_does_not(client: TestClient) -> None:
    first = _moderate(client, "pr_SUPER", "Gauni", "WhatsApp 0712345678")
    _moderate(client, "pr_SUPER", "Bangi kali")  # refused by the store: changes nothing
    assert _case(client, first["audit_log_id"])["status"] == "open"
    _moderate(client, "pr_SUPER", "Gauni", "Pamba safi")
    assert _case(client, first["audit_log_id"])["status"] == "superseded"


def test_decision_is_collected_and_acknowledged_by_the_store(client: TestClient) -> None:
    held = _moderate(client, "pr_DECIDE", "Gauni", "WhatsApp 0712345678")
    cid = held["audit_log_id"]
    decided = client.post(f"/admin/api/cases/{cid}/decide", json={"verdict": "approve", "note": "fine"}, headers=CONSOLE)
    assert decided.status_code == 200
    assert decided.json()["status"] == "approved" and decided.json()["delivery"] == "waiting"
    assert decided.json()["decided_by"] == "security admin"
    # Deciding twice is refused.
    assert client.post(f"/admin/api/cases/{cid}/decide", json={"verdict": "refuse"}, headers=CONSOLE).status_code == 409
    pending = client.get("/api/v1/review/decisions").json()["decisions"]
    mine = [d for d in pending if d["case_id"] == cid]
    assert mine and mine[0]["verdict"] == "approve" and mine[0]["listing_id"] == "pr_DECIDE"
    assert client.post(f"/api/v1/review/decisions/{cid}/ack", json={"outcome": "applied"}).json() == {"acknowledged": True}
    assert all(d["case_id"] != cid for d in client.get("/api/v1/review/decisions").json()["decisions"])
    assert _case(client, cid)["delivery"] == "applied"
    assert client.post(f"/api/v1/review/decisions/{cid}/ack", json={"outcome": "nonsense"}).status_code == 422


def test_escalation_keeps_no_images_and_no_reasons(client: TestClient, monkeypatch) -> None:
    from services import moderation_layer1
    real = moderation_layer1.ContentModerationLayer1.moderate

    def escalating(self, *a, **kw):
        out = real(self, *a, **kw)
        out.update(decision="ESCALATE", categories=["CHILD_SAFETY"])
        return out
    monkeypatch.setattr(moderation_layer1.ContentModerationLayer1, "moderate", escalating)
    files = [("files", ("x.png", _png(), "image/png"))]
    r = _moderate(client, "pr_ESC", "Picha", files=files)
    case = _case(client, r["audit_log_id"])
    assert case["status"] == "open" and case["thumbnails"] == [] and case["reasons"] == []
    assert client.get(f"/admin/api/cases/{r['audit_log_id']}/thumb/0.jpg").status_code == 404


def test_decision_needs_the_console_header(client: TestClient) -> None:
    held = _moderate(client, "pr_CSRF", "Gauni", "WhatsApp 0712345678")
    assert client.post(f"/admin/api/cases/{held['audit_log_id']}/decide", json={"verdict": "approve"}).status_code == 403


def test_console_is_local_only_without_a_password(monkeypatch) -> None:
    monkeypatch.delenv("MODERATION_ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("MODERATION_REQUIRE_API_KEY", raising=False)
    with TestClient(app, client=("203.0.113.9", 50000)) as remote:
        assert remote.get("/admin").status_code == 403
        assert remote.get("/admin/api/cases").status_code == 403


def test_console_needs_the_password_when_one_is_set(monkeypatch) -> None:
    monkeypatch.setenv("MODERATION_ADMIN_PASSWORD", "s3cret-pass")
    monkeypatch.delenv("MODERATION_API_KEY", raising=False)
    with TestClient(app, client=("203.0.113.9", 50000)) as c:
        res = c.get("/admin/api/summary")
        assert res.status_code == 401 and "Basic" in res.headers["www-authenticate"]
        assert c.get("/admin/api/summary", auth=("admin", "wrong")).status_code == 401
        ok = c.get("/admin/api/summary", auth=("admin", "s3cret-pass"))
        assert ok.status_code == 200 and "open" in ok.json()
        assert c.get("/admin", auth=("admin", "s3cret-pass")).status_code == 200


def test_console_stays_closed_on_a_server_without_a_password(monkeypatch) -> None:
    monkeypatch.delenv("MODERATION_ADMIN_PASSWORD", raising=False)
    monkeypatch.setenv("MODERATION_REQUIRE_API_KEY", "1")
    monkeypatch.setenv("MODERATION_API_KEY", "k" * 40)
    with TestClient(app, client=("127.0.0.1", 50000)) as c:
        assert c.get("/admin/api/summary").status_code == 403


def test_activity_asks_only_for_what_is_newer(monkeypatch) -> None:
    """The live Activity page polls with ?after=<newest id on screen> and gets only the new checks."""
    for name in ("MODERATION_ADMIN_PASSWORD", "MODERATION_REQUIRE_API_KEY", "MODERATION_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    from fastapi.testclient import TestClient
    from main import app
    with TestClient(app, client=("127.0.0.1", 50000)) as c:
        c.post("/moderate", data={"title": "Gauni la kitenge", "listing_id": "pr_live1", "seller_id": "sh_LIVE"})
        top = c.get("/admin/api/cases?view=all&current=true&limit=1").json()["cases"][0]["id"]
        assert c.get(f"/admin/api/cases?view=all&current=true&after={top}").json()["cases"] == []
        c.post("/moderate", data={"title": "Bangi kali", "listing_id": "pr_live2", "seller_id": "sh_LIVE"})
        new = c.get(f"/admin/api/cases?view=all&current=true&after={top}").json()["cases"]
        assert [x["listing_id"] for x in new] == ["pr_live2"]


def test_the_dashboard_names_its_script_by_version_so_an_update_is_never_half_loaded(client: TestClient) -> None:
    html = client.get("/admin").text
    js = int((Path(__file__).resolve().parent.parent / "static" / "admin.js").stat().st_mtime)
    assert f'src="/static/admin.js?v={js}"' in html and 'href="/static/admin.css?v=' in html
    assert client.get(f"/static/admin.js?v={js}").status_code == 200
