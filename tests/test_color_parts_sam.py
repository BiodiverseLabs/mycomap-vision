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
    m, model, _ = masker(Clock(), cache=2)
    for k in ("a", "b", "c", "a"):
        m.warm(k, lambda: "im")
    assert model.embeds == 4 and list(m.cache) == ["c", "a"]


def test_sam_and_its_embeddings_are_dropped_after_ten_idle_minutes():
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
