"""SAM for Color the parts (color_parts_sam.py): CPU only, loaded on first use, a photo's
embedding computed once, one job at a time, and unloaded when idle."""

import sys
import types

import numpy as np
import pytest

from mycomap_vision import color_parts_sam as cs


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FakeModel:
    def __init__(self):
        self.moved_to = []
        self.embeds = 0

    def to(self, device):
        self.moved_to.append(device)
        return self

    def eval(self):
        return self


def test_sam_is_loaded_on_the_cpu_and_never_moved_to_a_gpu(monkeypatch):
    model = FakeModel()
    fake = types.ModuleType("transformers")
    fake.SamModel = types.SimpleNamespace(from_pretrained=lambda name, **k: model)
    fake.SamProcessor = types.SimpleNamespace(from_pretrained=lambda name, **k: "proc")
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setattr(cs, "installed", lambda: True)
    proc, got = cs.load_sam()
    assert got is model and model.moved_to == ["cpu"] and cs.DEVICE == "cpu"


def test_without_transformers_sam_says_it_is_not_installed(monkeypatch):
    monkeypatch.setattr(cs, "installed", lambda: False)
    with pytest.raises(cs.SamUnavailable):
        cs.load_sam()


class FakeProc:
    """Enough of SamProcessor for SamMasker: tensors with .to(), and post_process_masks."""

    class _Batch(dict):
        def to(self, device):
            return self

    def __call__(self, im, input_points=None, input_labels=None, return_tensors=None):
        import torch
        b = self._Batch(pixel_values=torch.zeros(1), original_sizes=torch.tensor([[4, 4]]),
                        reshaped_input_sizes=torch.tensor([[4, 4]]))
        if input_points is not None:
            b["input_points"], b["input_labels"] = input_points, input_labels
        return b

    class image_processor:
        @staticmethod
        def post_process_masks(masks, *a):
            return [masks]


class FakeSamModel(FakeModel):
    def get_image_embeddings(self, pixel_values):
        self.embeds += 1
        return "emb"

    def __call__(self, image_embeddings, input_points, input_labels, multimask_output):
        import torch
        n = 3 if multimask_output else 1
        return types.SimpleNamespace(pred_masks=torch.ones(1, n, 4, 4, dtype=torch.bool),
                                     iou_scores=torch.full((1, 1, n), 0.5))


def masker(clock, **kw):
    model = FakeSamModel()
    loads = []

    def loader():
        loads.append(1)
        return FakeProc(), model
    return cs.SamMasker(loader=loader, clock=clock, watch=False, **kw), model, loads


def test_nothing_loads_until_asked_and_a_photo_s_embedding_is_made_once():
    pytest.importorskip("torch")
    clock = Clock()
    m, model, loads = masker(clock)
    assert not m.loaded and loads == []
    images = []
    image = lambda: images.append(1) or "im"
    masks, scores = m.masks("inat:1", image, [[1, 1]], [1], True)
    assert len(masks) == 3 and len(scores) == 3 and masks[0].dtype == bool
    m.masks("inat:1", image, [[2, 2]], [1], False)
    m.warm("inat:1", image)
    assert loads == [1] and model.embeds == 1 and images == [1]
    assert m.state()["device"] == "cpu" and m.state()["loaded"] is True


def test_only_the_last_few_photos_embeddings_are_kept():
    pytest.importorskip("torch")
    m, model, _ = masker(Clock(), cache=2)
    for k in ("a", "b", "c", "a"):
        m.warm(k, lambda: "im")
    assert model.embeds == 4 and list(m.cache) == ["c", "a"]


def test_sam_and_its_embeddings_are_dropped_after_ten_idle_minutes():
    pytest.importorskip("torch")
    clock = Clock()
    m, model, loads = masker(clock)
    m.warm("a", lambda: "im")
    clock.t += cs.IDLE_SECONDS - 1
    assert m.unload_if_idle() is False and m.loaded
    clock.t += 2
    assert m.unload_if_idle() is True
    assert not m.loaded and not m.cache
    m.warm("a", lambda: "im")             # the next request loads it again
    assert loads == [1, 1] and model.embeds == 2


def _real_sam_here() -> bool:
    """transformers installed and SAM's weights already in the local cache (never downloaded
    by a test)."""
    import importlib.util
    if importlib.util.find_spec("transformers") is None:
        return False
    from huggingface_hub import try_to_load_from_cache
    return isinstance(try_to_load_from_cache(cs.SAM_MODEL, "config.json"), str)


@pytest.mark.skipif(not _real_sam_here(), reason="needs transformers and SAM's cached weights")
def test_the_installed_transformers_runs_sam_and_a_click_colors_the_shape_clicked(monkeypatch):
    """The real SamModel/SamProcessor of whatever transformers is installed (the box's pin):
    a click on a dark disc off the centre of a light ground comes back as that disc, on
    the CPU."""
    from PIL import Image, ImageDraw

    from mycomap_vision import color_parts as cp
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    im = Image.new("RGB", (320, 240), (225, 220, 205))
    ImageDraw.Draw(im).ellipse((25, 135, 95, 205), fill=(90, 50, 30))
    disc = np.zeros((240, 320), bool)
    yy, xx = np.mgrid[:240, :320]
    disc[((xx - 60) / 35) ** 2 + ((yy - 170) / 35) ** 2 <= 1] = True
    m = cs.SamMasker(watch=False)
    sam = lambda p, l, mm: m.masks("disc", lambda: im, p, l, mm)  # noqa: E731
    mask = cp.part_mask(sam, 320, 240, [cp.start_click(60 / 320, 170 / 240)])
    assert str(next(m.model.parameters()).device) == "cpu"
    iou = (mask & disc).sum() / (mask | disc).sum()
    assert iou > 0.85, iou
