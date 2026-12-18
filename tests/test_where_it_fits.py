"""Where it fits is open to signed-out visitors (Steve, 2026-12-18: "lets make it a page on
vision"): a share page with its own link card, and the images it shows load from /assets/,
which anyone may read. It reads no feed, so nothing behind /api/ opens for it."""
from mycomap_vision import linkcards, signin

from test_signin import gated_site_with_pages


def test_the_page_answers_a_signed_out_visitor_when_the_site_needs_sign_in(conn, tmp_path):
    c = gated_site_with_pages(conn, tmp_path)
    assert c.get("/api/me").json()["user"] is None
    res = c.get("/where-it-fits")
    assert res.status_code == 200
    assert "<title>" in res.text


def test_its_images_load_signed_out_from_the_built_assets(conn, tmp_path):
    c = gated_site_with_pages(conn, tmp_path)
    (tmp_path / "dist" / "assets" / "feat-laccaria-abc123.jpg").write_bytes(b"\xff\xd8\xff")
    assert c.get("/assets/feat-laccaria-abc123.jpg").status_code == 200


def test_it_is_a_share_page_with_its_own_card_title():
    assert "/where-it-fits" in signin.SHARE_PAGES
    assert linkcards.SHARE_PAGES["/where-it-fits"] == "Where MycoMap Vision fits"


def test_a_page_next_to_it_still_needs_sign_in(conn, tmp_path):
    c = gated_site_with_pages(conn, tmp_path)
    res = c.get("/where-it-fits/anything")
    assert res.status_code == 302
    assert res.headers["location"].startswith("/auth/signin")
