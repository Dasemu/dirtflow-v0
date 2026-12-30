"""Held-out generation cases and their agreement with the reference build."""

import numpy as np

from cobbleflow import tasks

MODES = ("text", "image", "both")


def case(source: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """Whole-build generation in empty space, as constructed for training.

    Builds beyond the edit limits are resized to fit, so the reference is the
    fitted build. Returns before, target, edit and observed 64-cubes.
    """
    return tasks.construct(source, "scratch_void", np.random.default_rng(seed))


def score(
    result: np.ndarray, target: np.ndarray, edit: np.ndarray, blocks: np.ndarray
) -> dict[str, float]:
    """Compares registry IDs inside the edit.

    `blocks` maps a state ID to its block, ignoring properties. `iou` is over
    occupied cells; `state` and `block` are the shares of cells occupied in
    both grids whose state, or block, agrees. `exact` is the share of all
    edited cells with the reference state, air included.
    """
    result, target = result[edit], target[edit]
    made, wanted = result != 0, target != 0
    both = made & wanted
    union = int((made | wanted).sum())
    shared = int(both.sum())
    return dict(
        iou=shared / union if union else 1.0,
        state=float((result[both] == target[both]).mean()) if shared else 0.0,
        block=float((blocks[result[both]] == blocks[target[both]]).mean())
        if shared
        else 0.0,
        exact=float((result == target).mean()),
        occupied=float(made.mean()),
        reference_occupied=float(wanted.mean()),
    )


def block_ids(states: list[str]) -> np.ndarray:
    """One integer per block name for every state, in state order."""
    names: dict[str, int] = {}
    return np.array(
        [names.setdefault(state.split("[")[0], len(names)) for state in states],
        dtype=np.int64,
    )


def summarize(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Mean of every metric per mode, with the number of builds."""
    summary: dict[str, dict[str, float]] = {}
    for mode in MODES:
        chosen = [row["metrics"] for row in rows if row["mode"] == mode]
        if chosen:
            summary[mode] = {
                key: float(np.mean([m[key] for m in chosen])) for key in chosen[0]
            } | {"builds": len(chosen)}
    return summary
