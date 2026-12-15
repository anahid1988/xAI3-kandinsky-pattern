"""From pixels to rules: test hypotheses against a model, and extract rules from its behaviour.

* ``contrast_pool``        edited figures (render_edit) whose rule value we know from the edited
                           scene table; the probe set for everything below
* ``hypothesis_tests``     does the model side with a hypothesis or with the true rule where they disagree?
* ``probe_features``       human-readable features of each probe figure (counts, rule parts, violations)
* ``surrogate_tree``       shallow decision tree fitted to the MODEL's predictions; fidelity and coverage
* ``empirical_anchor``     Anchors-style rule (Ribeiro et al. 2018) whose precision and coverage are
                           measured on real probe figures the model classified
* ``embeddings`` / ``linear_probe``  is a concept decodable from the model's features? (decodable != used)
* ``export_popper``        optional: write the probe set as Prolog facts for the Popper ILP system

Why not the ``anchor-exp`` or ``alibi`` packages: ``alibi`` is under the Business Source License;
``anchor-exp`` (BSD) needs a classifier over the *feature vectors* it samples, but our model only
takes images, so it would explain a second surrogate rather than the model. ``empirical_anchor``
uses the same precision/coverage definitions, estimated on rendered figures the model really saw.
"""
from __future__ import annotations

import json
import random
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import torch

import kandinsky_model as km
import kandinsky_tools as kt
import kandinsky_xai as kx

# ---------------------------------------------------------------------------
# Edited scene tables (rule values without re-parsing)
# ---------------------------------------------------------------------------

def edit_table(scene: pd.DataFrame, edits: Sequence[dict]) -> pd.DataFrame:
    """The scene table after recolour / reshape / remove edits (positions are unchanged)."""
    s = scene.copy()
    s.attrs = {}
    for e in edits:
        i = s.index[s.id == e["id"]][0]
        if e["op"] == "recolor":
            s.at[i, "color"] = e["color"]
        elif e["op"] == "reshape":
            s.at[i, "shape"] = e["shape"]
        elif e["op"] == "remove":
            s = s.drop(index=i)
        else:
            raise ValueError(e["op"])
    return s.reset_index(drop=True)


def _render_greedy(img: np.ndarray, scene: pd.DataFrame, edits: Sequence[dict]) -> tuple[np.ndarray, list[dict]]:
    """Apply as many of ``edits`` as render without touching another object; return (image, applied)."""
    applied: list[dict] = []
    out = img
    for e in edits:
        try:
            out_new = kt.render_edit(img, scene, applied + [e])
        except kt.EditError:
            continue
        applied.append(e)
        out = out_new
    return out, applied


def _random_edit(r, rng: random.Random) -> dict:
    if rng.random() < 0.5:
        return {"op": "recolor", "id": int(r.id), "color": rng.choice([c for c in kt.COLORS if c != r.color])}
    return {"op": "reshape", "id": int(r.id), "shape": rng.choice([s for s in kt.SHAPES if s != r.shape])}


def contrast_pool(pattern: str, frame: pd.DataFrame, n_images: int = 40, seed: int = 0,
                  cache: bool = True) -> pd.DataFrame:
    """Edited versions of test figures, with the edited scene table and the true rule value.

    Any pattern: random recolour/reshape edits of k objects (k = 1, 2 for 4-object figures; 1, 4, 16
    for challenge-1) and removal of one object.
    challenge-1 additionally: on TRUE figures, k = 4 objects given a forbidden colour only, or a
    forbidden shape only; on counterfactual figures, 'repairs': every colour violation fixed, every
    shape violation fixed, or both (which makes the figure TRUE).

    Columns: image, base_path, base_label, kind, k, edits (json), table (DataFrame), truth.
    Cached in artifacts/<pattern>_contrasts.pkl when ``cache``.
    """
    path = km.ARTIFACT_DIR / f"{pattern}_contrasts.pkl"
    if cache and path.exists():
        return km.load_cache(path)
    rule = kt.rule_of(pattern)
    rng = random.Random(seed)
    c1 = pattern == "challenge1"
    if c1:
        base = pd.concat([frame[frame.source_label == "true"].sample(n=min(n_images, (frame.source_label == "true").sum()), random_state=seed),
                          frame[frame.source_label == "counterfactual"].sample(n=min(n_images, (frame.source_label == "counterfactual").sum()), random_state=seed)])
    else:
        base = frame.groupby("label", group_keys=False).sample(n=n_images // 2, random_state=seed)
    rows = []
    for b in base.itertuples():
        img = kt.load_image(b.path)
        scene = kt.parse_scene(img)
        objs = list(scene.itertuples())
        plans: list[tuple[str, int, list[dict]]] = []
        if not c1 or b.source_label == "true":
            for k in ((1, 4, 16) if c1 else (1, 2)):
                chosen = rng.sample(objs, min(k, len(objs)))
                plans.append((f"random edits", k, [_random_edit(r, rng) for r in chosen]))
            plans.append(("remove one", 1, [{"op": "remove", "id": int(rng.choice(objs).id)}]))
        if c1:
            status = kt.challenge1_object_status(scene).set_index("id")
            obj = scene.set_index("id")
            bs = kt.big_shapes(scene)
            single = [(oid, ks[0]) for oid, ks in bs["assignment"].items() if len(ks) == 1]
            if b.source_label == "true":
                rng.shuffle(single)
                bad_col = [{"op": "recolor", "id": o, "color": [c for c in kt.COLORS if c not in kt.ALLOWED_ON_BIG_SHAPE[k][1]][0]}
                           for o, k in single]
                bad_shp = [{"op": "reshape", "id": o, "shape": k} for o, k in single]
                plans.append(("colour violations only", 4, bad_col[:4]))
                plans.append(("shape violations only", 4, bad_shp[:8]))   # extra candidates: some reshapes touch neighbours
            else:
                fix_col, fix_shp = [], []
                for o, k in single:
                    if not status.at[o, "colour_ok"]:
                        fix_col.append({"op": "recolor", "id": o, "color": rng.choice(sorted(kt.ALLOWED_ON_BIG_SHAPE[k][1]))})
                    if not status.at[o, "shape_ok"]:
                        fix_shp.append({"op": "reshape", "id": o, "shape": rng.choice(sorted(kt.ALLOWED_ON_BIG_SHAPE[k][0]))})
                plans.append(("repair colours", len(fix_col), fix_col))
                plans.append(("repair shapes", len(fix_shp), fix_shp))
                plans.append(("repair both", len(fix_col) + len(fix_shp), fix_col + fix_shp))
        for kind, k, edits in plans:
            if not edits:
                continue
            new, applied = _render_greedy(img, scene, edits)
            if kind == "shape violations only":
                applied = applied[:4]
                new = kt.render_edit(img, scene, applied) if applied else img
            if not applied:
                continue
            table = edit_table(scene, applied)
            rows.append({"image": new, "base_path": b.path, "base_label": b.source_label, "kind": kind,
                         "k": len(applied), "planned_k": k, "edits": json.dumps(applied), "table": table,
                         "truth": int(bool(rule(table)))})
    out = pd.DataFrame(rows)
    if cache:
        km.ARTIFACT_DIR.mkdir(exist_ok=True)
        km.save_cache(out, path)
    return out


def original_probes(pattern: str, frame: pd.DataFrame, scenes: Sequence[pd.DataFrame] | None = None) -> pd.DataFrame:
    """Unedited figures in the same format as ``contrast_pool`` (kind = 'original')."""
    rows = []
    for i, r in enumerate(frame.itertuples()):
        sc = scenes[i] if scenes is not None else kt.parse_scene(r.path)
        rows.append({"image": None, "path": r.path, "base_path": r.path, "base_label": r.source_label,
                     "kind": "original", "k": 0, "edits": "[]", "table": sc,
                     "truth": int(bool(kt.rule_of(pattern)(sc)))})
    return pd.DataFrame(rows)


@torch.no_grad()
def model_outputs(model, cfg, probes: pd.DataFrame, batch: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """(P(true), penultimate embeddings) for every probe figure (column ``image`` or ``path``)."""
    model.eval()
    probs, embs = [], []
    imgs = [im if isinstance(im, np.ndarray) else kt.load_image(p)
            for im, p in zip(probes["image"], probes.get("path", probes["base_path"]))]
    for i in range(0, len(imgs), batch):
        x = kx.to_tensor(imgs[i:i + batch], cfg)
        f = model.forward_head(model.forward_features(x), pre_logits=True)
        z = model.get_classifier()(f)
        probs.append(z.softmax(1)[:, 1].numpy())
        embs.append(f.numpy())
    return np.concatenate(probs), np.concatenate(embs)


# ---------------------------------------------------------------------------
# Hypotheses against the model
# ---------------------------------------------------------------------------

def _safe(h: Callable, t: pd.DataFrame) -> float:
    try:
        return float(bool(h(t)))
    except Exception:
        return np.nan


def hypothesis_tests(hypotheses: dict[str, Callable], probes: pd.DataFrame, model_pred: np.ndarray) -> pd.DataFrame:
    """Per hypothesis: agreement with the model and with the truth on all probes, and, on the
    probes where the hypothesis and the true rule DISAGREE, whom the model sides with."""
    truth = probes["truth"].to_numpy()
    rows = []
    for name, h in hypotheses.items():
        hv = np.array([_safe(h, t) for t in probes["table"]])
        ok = ~np.isnan(hv)
        disc = ok & (hv != truth)
        rows.append({"hypothesis": name, "agrees with truth": float((hv[ok] == truth[ok]).mean()),
                     "agrees with model": float((hv[ok] == model_pred[ok]).mean()),
                     "contrasts where it differs from the rule": int(disc.sum()),
                     "model sides with hypothesis": float((model_pred[disc] == hv[disc]).mean()) if disc.any() else np.nan})
    return pd.DataFrame(rows).set_index("hypothesis")


# ---------------------------------------------------------------------------
# Features of each probe figure
# ---------------------------------------------------------------------------

def probe_features(pattern: str, tables: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Human-readable features per probe figure: ``kt.scene_features`` plus, for challenge-1,
    whether the big-shape structure is complete and how many objects violate the colour / shape
    constraint of their big shape."""
    rows = []
    for t in tables:
        f = kt.scene_features(t).drop(labels=["total_area_frac", "n_flagged"], errors="ignore")
        if pattern == "challenge1":
            st = kt.challenge1_object_status(t)
            f["structure_complete"] = int(kt.big_shapes(t)["complete"])
            f["n_colour_violations"] = int((st.colour_ok == False).sum())  # noqa: E712
            f["n_shape_violations"] = int((st.shape_ok == False).sum())   # noqa: E712
        rows.append(f)
    return pd.DataFrame(rows).astype(float)


# ---------------------------------------------------------------------------
# Surrogates fitted to the model's predictions
# ---------------------------------------------------------------------------

def surrogate_tree(X: pd.DataFrame, model_pred: np.ndarray, max_depth: int = 3, seed: int = 0) -> dict:
    """A shallow decision tree trained to imitate the model (not the labels).

    fidelity: share of held-out probes (5-fold cross-validation) on which the tree agrees with the
    model. Leaves: rule text, coverage (share of probes in the leaf) and the model's agreement in it."""
    from sklearn.model_selection import cross_val_predict
    from sklearn.tree import DecisionTreeClassifier, export_text
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=5, random_state=seed)
    cv = cross_val_predict(tree, X, model_pred, cv=5)
    tree.fit(X, model_pred)
    leaves = tree.apply(X)
    rows = []
    for leaf in np.unique(leaves):
        m = leaves == leaf
        pred = int(tree.classes_[tree.tree_.value[leaf][0].argmax()])
        rows.append({"leaf": int(leaf), "rule": _leaf_rule(tree, X.columns, leaf), "predicts": "TRUE" if pred else "false",
                     "coverage": float(m.mean()), "precision": float((model_pred[m] == pred).mean())})
    return {"tree": tree, "fidelity": float((cv == model_pred).mean()),
            "text": export_text(tree, feature_names=list(X.columns), show_weights=False),
            "leaves": pd.DataFrame(rows).sort_values("coverage", ascending=False).reset_index(drop=True)}


def _leaf_rule(tree, names, leaf: int) -> str:
    t = tree.tree_
    parent = {}
    for i in range(t.node_count):
        for child, side in ((t.children_left[i], "<="), (t.children_right[i], ">")):
            if child != -1:
                parent[child] = (i, side)
    conds, node = [], leaf
    while node in parent:
        p, side = parent[node]
        conds.append(f"{names[t.feature[p]]} {side} {t.threshold[p]:.1f}")
        node = p
    return " AND ".join(reversed(conds)) or "(all)"


def _predicates(X: pd.DataFrame, i: int) -> list[tuple[str, np.ndarray]]:
    """Candidate anchor predicates that hold for instance i: 'f == v' for small-integer features,
    'f <= v' and 'f >= v' at the instance's own value for the rest."""
    out = []
    x = X.iloc[i]
    for f in X.columns:
        col = X[f].to_numpy()
        v = x[f]
        if X[f].nunique() <= 6:
            out.append((f"{f} = {v:g}", col == v))
        out.append((f"{f} <= {v:g}", col <= v))
        out.append((f"{f} >= {v:g}", col >= v))
    return out


def empirical_anchor(X: pd.DataFrame, model_pred: np.ndarray, i: int, threshold: float = 0.95,
                     max_size: int = 3, beam: int = 5, min_cover: int = 5) -> dict:
    """Anchors-style explanation of the model's prediction for probe i: a conjunction of feature
    predicates that holds for i, such that among the probes it covers the model predicts what it
    predicted for i at least ``threshold`` of the time (precision), covering as many probes as
    possible (coverage). Beam search over conjunctions of up to ``max_size`` predicates; both
    measures are computed on the probe figures themselves."""
    target = model_pred[i]
    preds = _predicates(X, i)
    hit = model_pred == target

    def score(mask):
        n = int(mask.sum())
        return (hit[mask].mean() if n else 0.0), mask.mean(), n

    frontier = [((), np.ones(len(X), bool))]
    best = None
    for _ in range(max_size):
        cand = []
        for names, mask in frontier:
            for name, pm in preds:
                if name in names:
                    continue
                m = mask & pm
                prec, cov, n = score(m)
                if n >= min_cover:
                    cand.append((names + (name,), m, prec, cov))
        if not cand:
            break
        good = [c for c in cand if c[2] >= threshold]
        if good:
            best = max(good, key=lambda c: (c[3], -len(c[0])))
            break
        cand.sort(key=lambda c: (c[2], c[3]), reverse=True)
        frontier = [(c[0], c[1]) for c in cand[:beam]]
        best = cand[0]
    names, m, prec, cov = best
    return {"anchor": " AND ".join(names), "predicts": "TRUE" if target else "false",
            "precision": float(prec), "coverage": float(cov), "met_threshold": bool(prec >= threshold)}


# ---------------------------------------------------------------------------
# Linear probe: is a concept decodable from the model's features?
# ---------------------------------------------------------------------------

def linear_probe(emb: np.ndarray, concept: np.ndarray, groups: np.ndarray | None = None, seed: int = 0) -> dict:
    """Cross-validated accuracy of a logistic-regression probe that decodes a binary concept from
    the model's penultimate features, next to the majority-class baseline. Folds are grouped by
    base figure when ``groups`` is given (edited versions of one figure stay in one fold)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
    cv = GroupKFold(5) if groups is not None else StratifiedKFold(5, shuffle=True, random_state=seed)
    pred = cross_val_predict(clf, emb, concept, cv=cv, groups=groups)
    return {"probe_accuracy": float((pred == concept).mean()),
            "majority_baseline": float(max(concept.mean(), 1 - concept.mean())), "n": int(len(concept))}


# ---------------------------------------------------------------------------
# Optional: Popper (inductive logic programming) export
# ---------------------------------------------------------------------------

def export_popper(tables: Sequence[pd.DataFrame], labels: Sequence[int], folder: str,
                  big_shape: bool = True) -> None:
    """Write ``exs.pl``, ``bk.pl`` and ``bias.pl`` for Popper (github.com/logic-and-learning-lab/Popper).

    Figures are ``f<i>``; objects ``o<i>_<id>``. Facts: ``object(F, O)``, ``color(O, C)``,
    ``shape(O, S)``, and for challenge-1 ``on(O, K)`` (the big shape the object sits on).
    ``labels`` decides which examples are positive: pass the true labels to learn the rule, or the
    model's predictions to learn a rule that imitates the model.
    NOTE: this export was written for the session but NOT run: SWI-Prolog, which Popper needs, was
    not available on the machine the material was built on. Treat it as a starting point.
    """
    from pathlib import Path
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    exs, bk = [], [":- discontiguous object/2.", ":- discontiguous color/2.", ":- discontiguous shape/2.",
                   ":- discontiguous on/2."]
    for i, (t, y) in enumerate(zip(tables, labels)):
        exs.append(f"{'pos' if y else 'neg'}(f(f{i})).")
        assign = kt.big_shapes(t)["assignment"] if big_shape else {}
        for r in t.itertuples():
            o = f"o{i}_{int(r.id)}"
            bk += [f"object(f{i},{o}).", f"color({o},{r.color}).", f"shape({o},{r.shape})."]
            bk += [f"on({o},{k})." for k in assign.get(int(r.id), ())]
    bias = ["head_pred(f,1).", "body_pred(object,2).", "body_pred(color,2).", "body_pred(shape,2).",
            "body_pred(on,2)." if big_shape else "", "max_vars(5).", "max_body(5).", "max_clauses(3).",
            "type(f,(fig,)).", "type(object,(fig,obj)).", "type(color,(obj,col)).", "type(shape,(obj,shp)).",
            "type(on,(obj,shp))." if big_shape else ""]
    bk += [f"color_value({c})." for c in kt.COLORS] + [f"shape_value({s})." for s in kt.SHAPES]
    (d / "exs.pl").write_text("\n".join(exs) + "\n")
    (d / "bk.pl").write_text("\n".join(bk) + "\n")
    (d / "bias.pl").write_text("\n".join(b for b in bias if b) + "\n")
