"""Only the usual kinds of JPEG are decoded at a reduced scale on a Pillow older than 13."""

import io

import pytest
from PIL import Image, UnidentifiedImageError

from mycomap_vision import dhash, guards


def jpeg(progressive=False, side=640):
    buf = io.BytesIO()
    Image.linear_gradient("L").resize((side, side)).convert("RGB").save(
        buf, "JPEG", progressive=progressive)
    return buf.getvalue()


def relabelled(body, sof=0xC3):
    """The same file with its start-of-frame marker changed (never decoded here)."""
    at = body.index(b"\xff\xc0")
    return body[:at + 1] + bytes([sof]) + body[at + 2:]


@pytest.mark.parametrize("body", [jpeg(), jpeg(progressive=True)])
def test_usual_jpegs_are_drafted_exactly_as_before(body):
    ours, plain = Image.open(io.BytesIO(body)), Image.open(io.BytesIO(body))
    guards.draft(ours, "RGB", (100, 100), pillow="12.3.0")
    plain.draft("RGB", (100, 100))
    assert ours.size == plain.size != (640, 640)
    assert ours.tobytes() == plain.tobytes()


@pytest.mark.parametrize("sof", sorted(guards.OTHER_SOF))
def test_any_other_kind_is_found(sof):
    assert guards.unusual_jpeg(io.BytesIO(relabelled(jpeg(), sof)))


def test_stray_fill_and_early_segments_do_not_hide_it():
    body = relabelled(jpeg())
    app = b"\xff\xe5\x00\x06\xff\xc0ab"             # a segment that looks like a baseline frame
    for extra in (app, b"\x00\x11", b"\xff\xff\xff", b"\xff\x00", b"\xff\xd0"):
        assert guards.unusual_jpeg(io.BytesIO(body[:2] + extra + body[2:])), extra


def test_a_segment_that_mentions_another_kind_is_not_one():
    body = jpeg()
    assert not guards.unusual_jpeg(io.BytesIO(
        body[:2] + b"\xff\xe5\x00\x06\xff\xc3ab" + body[2:]))


def test_it_is_refused_unread_on_an_old_pillow_only(monkeypatch):
    calls = []

    class Img:
        fp = io.BytesIO(relabelled(jpeg()))

        def draft(self, *a):
            calls.append(a)
    with pytest.raises(UnidentifiedImageError):
        guards.draft(Img(), "RGB", (64, 64), pillow="12.3.0")
    assert calls == []
    guards.draft(Img(), "RGB", (64, 64), pillow="13.0.0")
    assert calls == [("RGB", (64, 64))]


def test_the_photo_hash_refuses_it_on_an_old_pillow(monkeypatch):
    monkeypatch.setattr(guards.PIL, "__version__", "12.3.0")
    with pytest.raises(UnidentifiedImageError):
        dhash.dhash64(relabelled(jpeg()))
    assert dhash.dhash64(jpeg()) >= 0


def test_no_code_drafts_a_photo_past_the_check():
    import re
    from pathlib import Path
    root = Path(guards.__file__).parent
    found = [f"{p.name}: {line.strip()}" for p in root.rglob("*.py")
             for line in p.read_text(encoding="utf-8").splitlines()
             if re.search(r"\b(?!guards\b)\w+\.draft\(", line) and "`" not in line]
    assert found == ["guards.py: img.draft(mode, size)"]
