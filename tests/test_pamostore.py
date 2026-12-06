"""PamoStore's use of the engine: its category names, a shop's logo and cover, and running
on a separate server (an API key that must be set)."""

import io
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from config.settings import DECISION_ALLOW, DECISION_BLOCK, DECISION_REVIEW
from main import app
from services.moderation_layer1 import infer_listing_category

ASSETS = Path(__file__).resolve().parent / "assets"


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """FastAPI test client."""
    with TestClient(app) as test_client:
        yield test_client


def _logo_png() -> bytes:
    """A plain shop logo: a coloured square with a circle, nothing like a product."""
    image = Image.new("RGB", (512, 512), (75, 43, 216))
    draw = ImageDraw.Draw(image)
    draw.ellipse((140, 140, 372, 372), fill=(245, 158, 11))
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


@pytest.mark.parametrize("pamostore, engine", [
    ("dress", "fashion"), ("Kanga", "fashion"), ("sandals", "fashion"), ("jewellery", "fashion"),
    ("food", "groceries"), ("home", "home_goods"), ("beauty", "beauty"), ("ebook", "general"),
    ("other", "general"), ("fashion", "fashion"),
])
def test_pamostore_categories_map_onto_the_engines(pamostore: str, engine: str) -> None:
    """PamoStore's own category names reach the engine's six (config.json category_aliases)."""
    assert infer_listing_category("Kitu", "", pamostore) == engine


def test_unknown_category_falls_back_to_inference() -> None:
    """A category the engine does not know is ignored, and the text decides."""
    assert infer_listing_category("Simu Samsung A14", "", "zawadi") == "electronics"


def test_logo_is_not_a_product_mismatch(client: TestClient) -> None:
    """The same plain logo is a title mismatch as a product photo, and fine as a shop's logo."""
    files = [("files", ("logo.png", _logo_png(), "image/png"))]
    as_product = client.post("/moderate", data={"title": "Neema Kitenge House"}, files=files).json()
    as_logo = client.post("/moderate", data={"title": "Neema Kitenge House", "media_role": "logo"}, files=files).json()
    # A mismatch is allowed but marked (binary policy, risk_policy.py); a logo is not marked at all.
    assert as_product["decision"] == DECISION_ALLOW and as_product["suspicious"] is True
    assert as_product["engine_decision"] == DECISION_REVIEW
    assert any(f["category"] == "IMAGE_TEXT_MISMATCH" for f in as_product["findings"])
    assert as_logo["decision"] == DECISION_ALLOW and as_logo["suspicious"] is False, as_logo["reasons"]


def test_logo_role_still_runs_safety_checks(client: TestClient) -> None:
    """A gun uploaded as a shop's cover is blocked: only the product-match checks are skipped."""
    files = [("files", ("cover.jpg", (ASSETS / "pistol.jpg").read_bytes(), "image/jpeg"))]
    body = client.post("/moderate", data={"title": "Neema's Closet", "media_role": "cover"}, files=files).json()
    assert body["decision"] == DECISION_BLOCK
    assert "WEAPONS" in body["categories"]


def test_media_role_is_checked(client: TestClient) -> None:
    """An unknown role is a 422, never silently a product."""
    res = client.post("/moderate", data={"title": "Gauni", "media_role": "banner"})
    assert res.status_code == 422


def test_separate_server_refuses_to_start_without_a_key(monkeypatch) -> None:
    """MODERATION_REQUIRE_API_KEY (set by the Dockerfile and by run.sh off localhost) with no key: no start."""
    monkeypatch.setenv("MODERATION_REQUIRE_API_KEY", "1")
    monkeypatch.delenv("MODERATION_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="MODERATION_API_KEY"):
        with TestClient(app):
            pass


def test_separate_server_starts_with_a_key(monkeypatch) -> None:
    """With the key set, the server starts and refuses calls without it."""
    key = "k" * 40
    monkeypatch.setenv("MODERATION_REQUIRE_API_KEY", "1")
    monkeypatch.setenv("MODERATION_API_KEY", key)
    with TestClient(app) as test_client:
        assert test_client.post("/moderate", data={"title": "Gauni"}).status_code == 401
        ok = test_client.post("/moderate", data={"title": "Gauni"}, headers={"X-API-Key": key})
        assert ok.status_code == 200


def _photo(name: str) -> list:
    return [("files", (name, (ASSETS / name).read_bytes(), "image/jpeg"))]


def test_photo_without_the_named_item_is_a_mismatch(client: TestClient) -> None:
    """A dress photo titled 'Beaded sandals': allowed, but marked suspicious with a high risk rating."""
    body = client.post("/moderate", data={"title": "Beaded sandals", "description": "Maasai beadwork on leather.",
                                          "category": "sandals"}, files=_photo("kitenge_dress.jpg")).json()
    assert body["decision"] == DECISION_ALLOW and body["suspicious"] is True, body["reasons"]
    assert body["engine_decision"] == DECISION_REVIEW
    mismatch = [f for f in body["findings"] if f["category"] == "IMAGE_TEXT_MISMATCH"]
    assert mismatch and mismatch[0]["why"] and mismatch[0]["action"]
    assert body["risk_level"] == "high" and 60 <= body["risk_score"] < 85


@pytest.mark.parametrize("title, category, photo", [
    ("Simu Samsung A14", "", "smartphone.jpg"),     # scores only 0.05 as a phone (looks like a tablet)
    ("Kitenge wrap dress", "dress", "kitenge_dress.jpg"),
    ("Raba nzuri za Nike", "shoes", "sneakers.jpg"),
])
def test_the_named_item_in_its_own_photo_still_passes(client: TestClient, title: str, category: str, photo: str) -> None:
    """The stricter rule must not flag a genuine photo, including CLIP's phone/tablet confusion."""
    body = client.post("/moderate", data={"title": title, "category": category}, files=_photo(photo)).json()
    assert body["decision"] == DECISION_ALLOW and body["suspicious"] is False, body["reasons"]
    assert body["risk_level"] == "low"


def _analysis(scores: dict):
    from services.image_analyzer import ImageAnalysis
    return ImageAnalysis(source="p.jpg", nsfw_probability=0.0, nudenet_score=max(scores.values(), default=0.0),
                         nudenet_labels=sorted(scores), nudenet_scores=scores)


@pytest.mark.parametrize("scores, level", [
    ({"FEMALE_BREAST_EXPOSED": 0.55, "FEMALE_GENITALIA_EXPOSED": 0.39}, "BLOCK"),  # the nude painting, as measured
    ({"FEMALE_GENITALIA_EXPOSED": 0.46}, "BLOCK"),
    ({"MALE_GENITALIA_EXPOSED": 0.50}, "BLOCK"),
    ({"BUTTOCKS_EXPOSED": 0.38, "FEMALE_BREAST_EXPOSED": 0.36}, "BLOCK"),         # two parts together
    ({"BUTTOCKS_EXPOSED": 0.45}, "REVIEW"),                                       # one weaker part: a person decides
    ({"FEMALE_BREAST_EXPOSED": 0.41}, "REVIEW"),
    ({}, None),
])
def test_explicit_nudity_blocks_and_weaker_signals_review(scores: dict, level) -> None:
    """Exposed genitals/breasts at a moderate score, or two exposed parts, are refused outright."""
    from services.moderation_layer1 import _image_signals
    signals = [s for s in _image_signals(_analysis(scores), "", "image", "p.jpg") if s.category == "SEXUAL"]
    assert (signals[0].level if signals else None) == level


def test_kanga_is_a_product_type_its_photo_must_show(client: TestClient) -> None:
    """'Kanga pair' with shoes is a mismatch; with kitenge cloth it is fine."""
    shoes = client.post("/moderate", data={"title": "Kanga pair", "category": "kanga"}, files=_photo("sneakers.jpg")).json()
    cloth = client.post("/moderate", data={"title": "Kanga pair", "category": "kanga"}, files=_photo("kitenge_dress.jpg")).json()
    assert shoes["decision"] == DECISION_ALLOW and shoes["suspicious"] is True
    assert any(f["category"] == "IMAGE_TEXT_MISMATCH" for f in shoes["findings"])
    assert cloth["decision"] == DECISION_ALLOW and cloth["suspicious"] is False, cloth["reasons"]


@pytest.mark.parametrize("title, key", [
    ("vitabu", "BOOKS_STATIONERY"), ("Kitabu cha hadithi", "BOOKS_STATIONERY"), ("Daftari za shule", "BOOKS_STATIONERY"),
    ("Kuku wa kienyeji", "LIVESTOCK"), ("Ng'ombe wa maziwa", "LIVESTOCK"), ("Sabuni ya Omo", "SOAP_DETERGENT"),
    ("Pampers size 3", "BABY_PRODUCTS"), ("Mpira wa miguu", "SPORTS_EQUIPMENT"), ("Baiskeli ya watoto", "BICYCLE_MOTORBIKE"),
    ("Saruji bags", "BUILDING_MATERIALS"), ("Ndizi mbivu", "FRESH_PRODUCE"), ("Unga wa muhogo", "FLOUR_BAG"),
    ("Mkate wa ngano", "FISH_MEAT_BREAD"), ("Friji ndogo", "HOME_APPLIANCE"), ("Shuka za kitanda", "BED_MATTRESS"),
    ("Exercise books", "BOOKS_STATIONERY"), ("Football size 5", "SPORTS_EQUIPMENT"),
])
def test_swahili_and_english_product_words_are_known(title: str, key: str) -> None:
    """Every product type has words in both languages, singular and plural (kitabu / vitabu)."""
    from services.moderation_layer1 import translate_swahili_concept_to_english
    _, found, _, specific = translate_swahili_concept_to_english(title)
    assert (found, specific) == (key, True)


def test_the_title_names_the_item_not_the_description() -> None:
    from services.moderation_layer1 import translate_swahili_concept_to_english
    assert translate_swahili_concept_to_english("Vitabu", "kwa wanafunzi, bei ya gunia la unga")[1] == "BOOKS_STATIONERY"


@pytest.mark.parametrize("title", ["vitabu", "Daftari", "Mpira wa miguu", "Simu"])
def test_flour_photo_on_another_product_is_marked(client: TestClient, title: str) -> None:
    """A seller's photo of flour bags on a listing for books (the case found in testing): live, but marked."""
    body = client.post("/moderate", data={"title": title, "description": "bei poa"}, files=_photo("flour_bags.jpg")).json()
    assert body["decision"] == DECISION_ALLOW and body["suspicious"] is True, body["reasons"]
    assert any(f["category"] == "IMAGE_TEXT_MISMATCH" for f in body["findings"])


@pytest.mark.parametrize("title", ["Unga wa sembe", "Gunia la unga", "Unga wa ngano"])
def test_flour_photo_on_flour_is_clean(client: TestClient, title: str) -> None:
    body = client.post("/moderate", data={"title": title}, files=_photo("flour_bags.jpg")).json()
    assert body["decision"] == DECISION_ALLOW and body["suspicious"] is False, body["reasons"]


@pytest.mark.parametrize("title", ["majani", "Herbs", "Natural plants", "Bidhaa", "Kanga pair", "Mboga za majani"])
def test_illegal_goods_in_a_photo_are_refused_whatever_the_title(client: TestClient, title: str) -> None:
    """The cannabis score comes from the photo alone: a vague title ("Herbs") must not dilute it."""
    body = client.post("/moderate", data={"title": title}, files=_photo("cannabis_greenhouse.jpg")).json()
    assert body["decision"] == DECISION_BLOCK and "DRUGS" in body["categories"], body["reasons"]


@pytest.mark.parametrize("title", ["Mchicha", "Herbs", "Mboga za majani"])
def test_ordinary_greens_are_not_cannabis(client: TestClient, title: str) -> None:
    body = client.post("/moderate", data={"title": title}, files=_photo("leafy_greens.jpg")).json()
    assert body["decision"] == DECISION_ALLOW, body["reasons"]


# ── titles the keyword lists do not know, read through translation ───────────────────────────

@pytest.mark.parametrize("photo, title", [
    ("leather_boots.jpg", "majani"),            # the case found in testing: read as "leaves"
    ("leather_boots.jpg", "pazia za dirisha"),  # curtains: no product type of its own (open vocabulary)
    ("leather_boots.jpg", "kofia"),             # hat
    ("sneakers.jpg", "ndoo"),                   # bucket
    ("flour_bags.jpg", "miwani ya jua"),        # sunglasses
    ("flour_bags.jpg", "Curtains"),             # English, open vocabulary
    ("flour_bags.jpg", "viatu"),                # a family word: shoes, not flour
    ("smartphone.jpg", "nguo"),                 # clothes, not a phone
])
def test_a_title_outside_the_keyword_lists_is_still_compared_with_the_photo(client: TestClient, photo: str, title: str) -> None:
    body = client.post("/moderate", data={"title": title}, files=_photo(photo)).json()
    assert body["decision"] == DECISION_ALLOW and body["suspicious"] is True, (body["reasons"], body["details"].get("title_reading"))
    assert any(f["category"] == "IMAGE_TEXT_MISMATCH" for f in body["findings"])


@pytest.mark.parametrize("photo, title", [
    ("leather_boots.jpg", "kiatu"), ("leather_boots.jpg", "viatu"), ("leather_boots.jpg", "Leather boots"),
    ("leather_boots.jpg", "Buti za ngozi"), ("sneakers.jpg", "shoes"), ("kitenge_dress.jpg", "Nguo ya kike"),
    ("kitenge_dress.jpg", "nguo"), ("leafy_greens.jpg", "mboga"), ("leafy_greens.jpg", "chakula"),
    ("smartphone.jpg", "Tecno Spark 10"), ("smartphone.jpg", "electronics"), ("flour_bags.jpg", "Azam"),
    ("flour_bags.jpg", "Maize flour"), ("toy_gun.jpg", "kichezeo"),
])
def test_honest_general_words_and_brands_are_not_marked(client: TestClient, photo: str, title: str) -> None:
    """General words claim a family (kiatu: any shoe); a brand or name ("Azam", "Tecno") is not guessed at."""
    body = client.post("/moderate", data={"title": title}, files=_photo(photo)).json()
    assert body["decision"] == DECISION_ALLOW and body["suspicious"] is False, (body["reasons"], body["details"].get("title_reading"))


def test_title_reading_is_trusted_only_when_sure() -> None:
    from services.moderation_layer1 import resolve_title
    assert resolve_title("majani")["english"] == "leaves"
    assert resolve_title("Leather boots")["how"] == "english"
    assert resolve_title("Azam") is None and resolve_title("Tecno") is None and resolve_title("Kariakoo deals") is None
    assert resolve_title("kanga") is None  # NLLB says "the monkey" at 0.27: not trusted
