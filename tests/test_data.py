import json

import numpy as np
import pytest
import torch

from cobbleflow import bundle, tasks
from cobbleflow.data import Dataset
from cobbleflow.model.features import TASK_NAMES


@pytest.fixture
def sources(tmp_path):
    null = np.zeros((77, 768), dtype=np.float32)
    np.save(tmp_path / "null_text.npy", null)
    metadata = dict(
        assets={"registry": "registry-identity"},
        null_text_sha256=bundle.sha256(tmp_path / "null_text.npy"),
    )
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    records = []
    for i in range(4):
        source = np.full((5 + i, 6, 4), 2 + i % 2, dtype=np.int64)
        path = tmp_path / f"{i}.npz"
        np.savez_compressed(
            path, source=source, text=np.full((1, 77, 768), i, np.float32)
        )
        records.append(
            dict(
                kind="source",
                path=path.name,
                sha256=bundle.sha256(path),
                captions=["a stone wall"],
                domain=i // 2,
                material=3,
            )
        )
    index = tmp_path / "index.jsonl"
    index.write_text("\n".join(json.dumps(row) for row in records))
    return index, metadata


@pytest.mark.parametrize("stage", ["structure", "materials"])
def test_fragment_sources_are_never_whole_objects(sources, stage):
    index, metadata = sources
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    for row in rows:
        row["fragment"] = row["domain"] == 0
    index.write_text("\n".join(json.dumps(row) for row in rows))
    data = Dataset(index, 4, metadata["assets"])
    seen = set()
    for seed in range(40):
        example = data.sample(seed, stage=stage)
        assert example.domain == 0 and example.fragment
        assert TASK_NAMES[example.task] in TASK_NAMES[2:]
        assert example.edit.sum() <= 10_000
        seen.add(example.task)
    assert len(seen) >= 3
    # Unmarked rows keep whole-object training
    replay = data.sample(0, replay_share=1, stage="structure")
    assert replay.task == 0 and not replay.fragment
    rows[0]["fragment"] = "yes"
    index.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError, match="fragment must be a boolean"):
        Dataset(index, 4, metadata["assets"])


@pytest.mark.parametrize("stage", ["structure", "materials"])
def test_online_tasks_are_repeatable_and_vary(sources, stage):
    index, metadata = sources
    data = Dataset(index, 4, metadata["assets"])
    tasks_seen, masks = set(), set()
    for seed in range(12):
        a, b = [data.sample(seed, stage=stage) for _ in range(2)]
        for name in ("before", "target", "edit", "observed", "text", "null_text"):
            assert torch.equal(getattr(a, name), getattr(b, name))
        a.validate(4)
        tasks_seen.add(a.task)
        masks.add(a.edit.numpy().tobytes())
    assert len(tasks_seen) >= 3 and len(masks) >= 3
    replay = data.sample(0, replay_share=1, stage="structure")
    assert replay.domain == 1 and replay.task == 0
    assert replay.edit.sum() == 58**3


def test_prepared_identity_binds_assets_null_and_metadata(sources):
    index, metadata = sources
    original = Dataset(index, 4, metadata["assets"]).sha256
    with pytest.raises(ValueError, match="registry or text encoder"):
        Dataset(index, 4, {"registry": "another-registry"})
    metadata["revision"] = 2
    (index.parent / "metadata.json").write_text(json.dumps(metadata))
    assert Dataset(index, 4).sha256 != original
    np.save(index.parent / "null_text.npy", np.ones((77, 768), np.float32))
    with pytest.raises(ValueError, match="null-text"):
        Dataset(index, 4)


def add_images(index, rows=(0, 2)):
    """Copies the prepared data and adds three float16 views [3,5,16] to rows."""
    root = index.parent / "with-images"
    root.mkdir()
    records = [json.loads(line) for line in index.read_text().splitlines()]
    views = {}
    for i, row in enumerate(records):
        with np.load(index.parent / row["path"]) as archive:
            arrays = dict(archive)
        if i in rows:
            views[i] = np.random.default_rng(i).normal(size=(3, 5, 16))
            arrays["image"] = views[i].astype(np.float16)
        np.savez_compressed(root / row["path"], **arrays)
        row["sha256"] = bundle.sha256(root / row["path"])
    for name in ("null_text.npy", "metadata.json"):
        (root / name).write_bytes((index.parent / name).read_bytes())
    (root / "index.jsonl").write_text("\n".join(json.dumps(r) for r in records))
    return root / "index.jsonl", views


@pytest.mark.parametrize("stage", ["structure", "materials"])
def test_image_views_leave_other_draws_unchanged(sources, stage):
    index, metadata = sources
    plain = Dataset(index, 4, metadata["assets"])
    images, views = add_images(index)
    data = Dataset(images, 4, metadata["assets"])
    seen = set()
    for seed in range(24):
        a, b = plain.sample(seed, stage=stage), data.sample(seed, stage=stage)
        assert a.image is None
        same = all(
            torch.equal(getattr(a, name), getattr(b, name))
            for name in ("before", "target", "edit", "observed", "text", "null_text")
        )
        if b.image is None:
            assert same and a.task == b.task
            assert (a.active is None) == (b.active is None)
            assert a.active is None or torch.equal(a.active, b.active)
            continue
        # The view is drawn last for structure; materials draw more afterwards
        if stage == "structure":
            assert same and a.task == b.task
        assert b.image.dtype == torch.float32 and b.image.shape == (5, 16)
        match = [
            (row, view)
            for row, v in views.items()
            for view in range(3)
            if torch.equal(
                torch.from_numpy(v[view].astype(np.float16)).float(), b.image
            )
        ]
        assert len(match) == 1
        seen.add(match[0])
        assert torch.equal(data.sample(seed, stage=stage).image, b.image)
    assert len(seen) >= 3


def test_prepared_images_bind_encoder_identity(sources):
    index, metadata = sources
    identity = dict(name="a", revision=None, channels=16, image_size=28, sha256="1")
    metadata["image_encoder"] = identity
    (index.parent / "metadata.json").write_text(json.dumps(metadata))
    Dataset(index, 4)
    Dataset(index, 4, metadata["assets"], identity | dict(name="b"))
    for other in (None, identity | dict(sha256="2"), identity | dict(image_size=56)):
        with pytest.raises(ValueError, match="image encoder"):
            Dataset(index, 4, metadata["assets"], other)


def test_large_thin_object_survives_fitting():
    source = np.zeros((200, 5, 100), dtype=np.int64)
    source[:, 2, 49] = 3
    source[100, 2, :] = 2
    result, box = tasks.fit(source, np.random.default_rng(0))
    assert box.max() <= 58 and np.prod(box) <= 10_000
    assert (result != 0).any(axis=(1, 2)).all()
    assert (result != 0).any(axis=(0, 1)).all()
