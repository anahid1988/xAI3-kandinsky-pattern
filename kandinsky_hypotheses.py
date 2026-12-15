"""Write a hypothesis about a Kandinsky rule as a Python predicate, and test it.

A hypothesis is a function ``scene -> bool``. ``scene`` is the table ``parse_scene`` returns:
one row per object, with columns ``color`` (red/yellow/blue), ``shape`` (circle/square/triangle),
``size`` (fraction of the image width), ``x``, ``y`` (centre, fractions of the width), and more.

Helpers below keep predicates short. Example::

    @hypothesis("twopairs", "group A: two pairs, one of them same colour")
    def h(scene):
        return count_pairs(scene, same=["shape"]) >= 2 and exists_pair(scene, same=["shape", "color"])

Register predicates with ``@hypothesis(pattern, name)`` in ``hypotheses.py`` so that notebook 04
can test them against the model as well.
"""
from __future__ import annotations

import itertools
from collections import Counter
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

import kandinsky_tools as kt

Scene = pd.DataFrame
Predicate = Callable[[Scene], bool]

# pattern -> {name: predicate}
REGISTRY: dict[str, dict[str, Predicate]] = {}


def hypothesis(pattern: str, name: str) -> Callable[[Predicate], Predicate]:
    """Decorator: register a predicate as a hypothesis about ``pattern``."""
    def deco(fn: Predicate) -> Predicate:
        REGISTRY.setdefault(pattern, {})[name] = fn
        fn.hypothesis_name = name
        return fn
    return deco


# ---------------------------------------------------------------------------
# Helpers over the scene table
# ---------------------------------------------------------------------------

def objects(scene: Scene, color: str | None = None, shape: str | None = None) -> Scene:
    """Rows matching a colour and/or shape (None = any)."""
    m = np.ones(len(scene), bool)
    if color is not None:
        m &= (scene["color"] == color).to_numpy()
    if shape is not None:
        m &= (scene["shape"] == shape).to_numpy()
    return scene[m]


def count(scene: Scene, color: str | None = None, shape: str | None = None) -> int:
    """Number of objects with this colour and/or shape. ``count(s)`` = all objects."""
    return len(objects(scene, color, shape))


def has(scene: Scene, color: str | None = None, shape: str | None = None) -> bool:
    return count(scene, color, shape) > 0


def n_distinct(scene: Scene, attr: str) -> int:
    """Number of distinct values of ``attr`` ('color' or 'shape')."""
    return int(scene[attr].nunique())


def all_same(scene: Scene, attr: str) -> bool:
    return n_distinct(scene, attr) <= 1


def value_counts(scene: Scene, attr: str) -> dict[str, int]:
    """e.g. value_counts(s, 'shape') -> {'circle': 2, 'square': 2}"""
    return dict(Counter(scene[attr]))


def pairs(scene: Scene, same: Sequence[str] = (), different: Sequence[str] = ()) -> list[tuple[int, int]]:
    """All pairs of object ids that agree on every attribute in ``same`` and differ on every
    attribute in ``different``. Attributes: 'color', 'shape'."""
    rows = list(scene[["id", "color", "shape"]].itertuples(index=False))
    out = []
    for a, b in itertools.combinations(rows, 2):
        if all(getattr(a, k) == getattr(b, k) for k in same) and all(getattr(a, k) != getattr(b, k) for k in different):
            out.append((int(a.id), int(b.id)))
    return out


def exists_pair(scene: Scene, same: Sequence[str] = (), different: Sequence[str] = ()) -> bool:
    return len(pairs(scene, same, different)) > 0


def count_pairs(scene: Scene, same: Sequence[str] = (), different: Sequence[str] = ()) -> int:
    return len(pairs(scene, same, different))


def biggest(scene: Scene) -> pd.Series:
    return scene.loc[scene["size"].idxmax()]


def smallest(scene: Scene) -> pd.Series:
    return scene.loc[scene["size"].idxmin()]


def left_of(a: pd.Series, b: pd.Series) -> bool:
    return bool(a["x"] < b["x"])


def above(a: pd.Series, b: pd.Series) -> bool:
    return bool(a["y"] < b["y"])


# --- challenge-nr-1 helpers ---------------------------------------------------

def big_shape_kinds(scene: Scene) -> tuple[str, ...]:
    """The big shapes the small objects form, e.g. ('circle', 'square'); () if none is found.
    (Fits the generator's geometry; see kandinsky_tools.big_shapes.)"""
    bs = kt.big_shapes(scene)
    return tuple(bs["kinds"]) if bs["complete"] else ()


def on_big_shape(scene: Scene, kind: str) -> Scene:
    """The small objects that lie on the big shape of type ``kind`` (empty if there is none)."""
    bs = kt.big_shapes(scene)
    if not bs["complete"]:
        return scene.iloc[0:0]
    ids = [oid for oid, ks in bs["assignment"].items() if kind in ks]
    return scene[scene["id"].isin(ids)]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def evaluate(predicate: Predicate, scenes: Sequence[Scene], labels: Sequence[int]) -> dict:
    """Accuracy of a predicate against the labels, with the confusion counts.
    A predicate that raises an exception on a scene counts as wrong there (the error is kept)."""
    preds, errors = [], 0
    for s in scenes:
        try:
            preds.append(int(bool(predicate(s))))
        except Exception:
            preds.append(-1)
            errors += 1
    p, y = np.array(preds), np.array(labels)
    return {"accuracy": float((p == y).mean()), "true_pos": int(((p == 1) & (y == 1)).sum()),
            "false_pos": int(((p == 1) & (y == 0)).sum()), "false_neg": int(((p == 0) & (y == 1)).sum()),
            "true_neg": int(((p == 0) & (y == 0)).sum()), "errors": errors, "n": len(y), "pred": p}


def score_table(pattern: str, scenes: Sequence[Scene], labels: Sequence[int],
                hypotheses: dict[str, Predicate] | None = None) -> pd.DataFrame:
    """One row per registered hypothesis of ``pattern``: accuracy and error types."""
    hyps = REGISTRY.get(pattern, {}) if hypotheses is None else hypotheses
    rows = []
    for name, fn in hyps.items():
        r = evaluate(fn, scenes, labels)
        r.pop("pred")
        rows.append({"hypothesis": name, **r})
    return pd.DataFrame(rows).set_index("hypothesis").sort_values("accuracy", ascending=False) if rows else pd.DataFrame()


def failures(predicate: Predicate, frame: pd.DataFrame, scenes: Sequence[Scene]) -> pd.DataFrame:
    """Rows of ``frame`` (needs ``label``) where the predicate disagrees with the label."""
    r = evaluate(predicate, scenes, frame["label"].tolist())
    out = frame.assign(predicted=r["pred"])
    return out[out.predicted != out.label]


def save_to_file(fn: Predicate, path: str = "hypotheses.py") -> None:
    """Append a hypothesis (its source, with the @hypothesis line) to hypotheses.py, so that
    notebook 04 can test it against the model. Saving the same function again appends a newer
    version; the later definition wins when the file is imported."""
    import inspect
    from pathlib import Path
    src = inspect.getsource(fn)
    with Path(path).open("a", encoding="utf-8") as f:
        f.write("\n\n" + src.rstrip() + "\n")
    print(f"saved {getattr(fn, 'hypothesis_name', fn.__name__)!r} to {path}")
