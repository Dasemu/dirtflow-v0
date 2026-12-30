import numpy as np
import pytest

from cobbleflow import evaluation


def test_case_is_repeatable_whole_build_generation():
    source = np.full((70, 9, 12), 3, dtype=np.int64)
    a, b = evaluation.case(source, 4), evaluation.case(source, 4)
    for name in ("before", "target", "edit", "observed"):
        assert np.array_equal(a[name], b[name])
    assert not a["before"].any()
    assert a["edit"].sum() <= 10_000
    assert a["target"].any() and not a["target"][~a["edit"]].any()


def test_score_separates_shape_block_and_state():
    blocks = evaluation.block_ids(["air", "unknown", "a[x=0]", "a[x=1]", "b"])
    assert blocks.tolist() == [0, 1, 2, 2, 3]
    edit = np.zeros((4, 4, 4), dtype=bool)
    edit[:2] = True
    target = np.zeros((4, 4, 4), dtype=np.int64)
    target[0] = 2
    assert evaluation.score(target, target, edit, blocks) == dict(
        iou=1.0, state=1.0, block=1.0, exact=1.0, occupied=0.5, reference_occupied=0.5
    )
    result = target.copy()
    result[0, :2] = 3  # same block, other state
    result[0, 2] = 4  # another block
    result[0, 3] = 0  # missing
    result[1, 0] = 2  # extra
    result[3] = 4  # outside the edit: ignored
    metrics = evaluation.score(result, target, edit, blocks)
    assert metrics["iou"] == pytest.approx(12 / 20)
    assert metrics["state"] == 0
    assert metrics["block"] == pytest.approx(8 / 12)
    assert metrics["exact"] == pytest.approx(12 / 32)
    empty = evaluation.score(np.zeros_like(target), target, edit, blocks)
    assert empty["iou"] == 0 and empty["state"] == 0


def test_summary_averages_each_mode():
    rows = [
        dict(mode="text", metrics=dict(iou=0.2)),
        dict(mode="text", metrics=dict(iou=0.4)),
        dict(mode="both", metrics=dict(iou=1.0)),
    ]
    summary = evaluation.summarize(rows)
    assert summary["text"] == dict(iou=pytest.approx(0.3), builds=2)
    assert summary["both"]["iou"] == 1 and "image" not in summary
