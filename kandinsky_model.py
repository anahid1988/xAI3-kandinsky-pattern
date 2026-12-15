"""Model training and evaluation for the Kandinsky Patterns session.

Adapted from the colleague's notebook ``Kandinsky_XAI_Challenge-1.ipynb`` (data sampling,
timm ResNet18, AdamW + cosine schedule, early stopping on validation loss). Changes:

* augmentation policy is checked against each rule (see ``AUGMENTATION_AUDIT``);
* small training sets (N = 12, 50, 200) train for a minimum number of optimiser steps;
* evaluation is broken down by source folder (true / false / counterfactual) and on a
  minimal-edit test set built with ``kandinsky_tools.render_edit``.

Run before the session (CPU; about 1 h 45 min on a 2025 laptop CPU for everything):

    uv run python kandinsky_model.py train-all
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import kandinsky_tools as kt

HERE = Path(__file__).resolve().parent
# Trained models: $KANDINSKY_CHECKPOINT_DIR, else models/ next to this file if it exists (for servers
# where a folder named 'checkpoints' cannot be used), else checkpoints/.
CHECKPOINT_DIR = (Path(os.environ["KANDINSKY_CHECKPOINT_DIR"]).expanduser() if os.environ.get("KANDINSKY_CHECKPOINT_DIR")
                  else HERE / "models" if (HERE / "models").is_dir() else HERE / "checkpoints")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLASS_NAMES = ["false", "true"]

def default_threads(cap: int = 6) -> int:
    """CPU threads for PyTorch: at most ``cap``, and never more than this process may use (CPU
    affinity, cgroup quota). On shared servers PyTorch otherwise starts one thread per core of the
    whole machine (e.g. 128), which makes these small, one-figure-at-a-time computations far slower.
    Override with the environment variable KANDINSKY_THREADS."""
    if os.environ.get("KANDINSKY_THREADS"):
        return max(1, int(os.environ["KANDINSKY_THREADS"]))
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    for f, parse in (("/sys/fs/cgroup/cpu.max", lambda t: t.split()),
                     ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", lambda t: [t.strip(), open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read().strip()])):
        try:
            quota, period = parse(open(f).read())
            if quota not in ("max", "-1"):
                n = min(n, max(1, int(int(quota) / int(period))))
            break
        except Exception:
            continue
    return max(1, min(cap, n))


torch.set_num_threads(default_threads())


def _spawn():
    """Start helper processes fresh ('spawn'), never as forks of a notebook kernel that has already
    used PyTorch's thread pool: such forks can hang forever on Linux."""
    import multiprocessing
    return multiprocessing.get_context("spawn")

# Patterns with labels that get a model, ordered from simple to complex.
TRAIN_PATTERNS = ["onered", "onetriangle", "twopairs", "challenge1"]
LEARNING_CURVE_N = [12, 50, 200]          # plus "full"
LEARNING_CURVE_SEEDS = [0, 1, 2]


@dataclass
class TrainConfig:
    seed: int = 42
    model_name: str = "resnet18"
    pretrained: bool = True
    image_size: int = 224
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    max_epochs: int = 8              # colleague: 12; pretrained ResNet18 converges in a few epochs
    patience: int = 3
    min_steps: int = 40              # small training sets still get this many optimiser steps
    augmentation: str = "rule_safe"  # "rule_safe" | "colleague"
    freeze_stem: bool = True         # freeze conv1/bn1/layer1 (generic edge filters): ~40% faster on CPU
    # More threads are slower on hybrid laptop CPUs (benchmarked: 6 threads ~12 img/s, 12 threads ~3 img/s).
    num_threads: int = field(default_factory=default_threads)


# ---------------------------------------------------------------------------
# Augmentations
# ---------------------------------------------------------------------------

AUGMENTATION_AUDIT = pd.DataFrame([
    {"augmentation": "RandomResizedCrop(scale=0.85-1, ratio=3/4-4/3)", "colleague": True, "rule_safe": False,
     "risk": "crops up to ~8% per side: can cut off or remove objects near the border (flips 'contains a red "
             "object' when the only red object is cut); the aspect-ratio jitter turns circles into ellipses and "
             "squares into rectangles, which corrupts shape rules"},
    {"augmentation": "RandomHorizontalFlip(p=0.5)", "colleague": True, "rule_safe": True,
     "risk": "none for these four rules: no rule refers to left/right, and upright triangles (small and big) are "
             "mirror-symmetric. A rule such as 'red left of blue' would be broken by it. Vertical flips are NOT "
             "safe: they produce downward triangles that never occur in the data"},
    {"augmentation": "ColorJitter(brightness, contrast, saturation=0.08)", "colleague": True, "rule_safe": False,
     "risk": "hue is not jittered, so colour categories survive; but the images have three flat colours and the "
             "rules depend on them, so jitter adds no useful invariance and only blurs the colour evidence"},
])


def make_transforms(cfg: TrainConfig) -> tuple[transforms.Compose, transforms.Compose]:
    """Train and eval transforms. ``rule_safe`` keeps only the horizontal flip (see AUGMENTATION_AUDIT)."""
    norm = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    resize = transforms.Resize((cfg.image_size, cfg.image_size), antialias=True)
    if cfg.augmentation == "colleague":
        train = [resize, transforms.RandomResizedCrop(cfg.image_size, scale=(0.85, 1.0), antialias=True),
                 transforms.RandomHorizontalFlip(0.5),
                 transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.08)]
    elif cfg.augmentation == "rule_safe":
        train = [resize, transforms.RandomHorizontalFlip(0.5)]
    else:
        raise ValueError(cfg.augmentation)
    return transforms.Compose(train + norm), transforms.Compose([resize] + norm)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def binary_table(root: Path, pattern: str, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(used, pool). For challenge1: the colleague's sampling (all true; negatives = 1/3 false +
    2/3 counterfactual, as many as true). ``pool`` holds the unused negatives (extra test data)."""
    if pattern in kt.DERIVED:
        return derived_table(root, pattern, seed)
    t = kt.pattern_table(root, pattern)
    if pattern != "challenge1":
        return t.reset_index(drop=True), t.iloc[0:0]
    true = t[t.source_label == "true"]
    n = len(true)
    n_false = int(round(n / 3))
    fal = t[t.source_label == "false"].sample(n=n_false, random_state=seed)
    cf = t[t.source_label == "counterfactual"].sample(n=n - n_false, random_state=seed + 1)
    used = pd.concat([true, fal, cf]).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    pool = t[~t.path.isin(used.path)].reset_index(drop=True)
    return used, pool


def derived_table(root: Path, pattern: str, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(used, pool) for a derived pattern (``kt.DERIVED``): images of the source folders relabelled
    by the derived rule. ``used`` is a class-balanced sample of the rows that pass ``train_filter``;
    ``pool`` holds every other source image with its derived label. ``source_label`` is the derived
    label ("true"/"false"); ``origin`` names the original folder."""
    d = kt.DERIVED[pattern]
    feats = pd.concat([scene_tables(root, p)[0].assign(origin=lambda f, p=p: p + "/" + f.source_label)
                       for p in d.sources], ignore_index=True)
    feats["label"] = d.label(feats).to_numpy()
    feats["source_label"] = np.where(feats.label == 1, "true", "false")
    ok = d.train_filter(feats).to_numpy()
    elig = feats[ok]
    n = int(elig.label.value_counts().min())
    used = (pd.concat([g.sample(n=n, random_state=seed) for _, g in elig.groupby("label")])
            .sample(frac=1.0, random_state=seed))
    pool = feats[~feats.path.isin(used.path)]
    cols = ["path", "file", "source_label", "label", "origin"]
    return used[cols].reset_index(drop=True), pool[cols].reset_index(drop=True)


def split_table(df: pd.DataFrame, seed: int = 42, val: float = 0.15, test: float | None = None
                ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified (by source folder) train / validation / test split.

    Test fraction 0.15 (colleague's split), or 0.30 for the 100-image patterns so that the
    test set is not just 15 images."""
    if test is None:
        test = 0.15 if len(df) >= 500 else 0.30
    strat = df["source_label"]
    trval, te = train_test_split(df, test_size=test, stratify=strat, random_state=seed)
    tr, va = train_test_split(trval, test_size=val / (1 - test), stratify=trval["source_label"],
                              random_state=seed)
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


def subsample_train(train: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    """Balanced subset of n training images (half true, half negative; negatives keep their mix)."""
    if n is None or n >= len(train):
        return train
    pos = train[train.label == 1].sample(n=n // 2, random_state=seed)
    neg = train[train.label == 0].sample(n=n - n // 2, random_state=seed)
    return pd.concat([pos, neg]).sample(frac=1.0, random_state=seed).reset_index(drop=True)


class ImageTable(Dataset):
    """Images from file paths (column ``path``) or in-memory arrays (column ``image``)."""

    def __init__(self, frame: pd.DataFrame, transform) -> None:
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, i: int):
        row = self.frame.iloc[i]
        if "image" in row and isinstance(row["image"], np.ndarray):
            img = Image.fromarray(row["image"])
        else:
            img = Image.open(row["path"]).convert("RGB")
        return self.transform(img), int(row.get("label", -1))


def augmentation_audit(frame: pd.DataFrame, pattern: str, repeats: int = 3, seed: int = 0) -> pd.DataFrame:
    """Apply each training augmentation at native resolution and re-parse the result.

    Reports, per augmentation, how often the visible object count changes (objects cut off or
    lost) and how often the ground-truth rule, as read by the parser, changes value. A label-
    preserving augmentation should score 0% on the second column.
    """
    torch.manual_seed(seed)
    rule = kt.rule_of(pattern)
    augs = {
        "RandomResizedCrop": lambda hw: transforms.RandomResizedCrop(hw, scale=(0.85, 1.0), antialias=True),
        "HorizontalFlip": lambda hw: transforms.RandomHorizontalFlip(1.0),
        "ColorJitter": lambda hw: transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.08),
    }
    rows = []
    for r in frame.itertuples():
        img = Image.open(r.path).convert("RGB")
        base = kt.parse_scene(np.asarray(img))
        before = bool(rule(base))
        for name, make in augs.items():
            t = make(img.size[::-1])
            for _ in range(repeats):
                s = kt.parse_scene(np.asarray(t(img)))
                rows.append({"augmentation": name, "count_changed": len(s) != len(base),
                             "rule_changed": bool(rule(s)) != before})
    out = pd.DataFrame(rows).groupby("augmentation", sort=False).mean() * 100
    return out.round(1).rename(columns={"count_changed": "object count changed %",
                                        "rule_changed": "rule value changed %"})


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_classifier(cfg: TrainConfig, pretrained: bool | None = None) -> nn.Module:
    import timm
    pre = cfg.pretrained if pretrained is None else pretrained
    try:
        model = timm.create_model(cfg.model_name, pretrained=pre, num_classes=2)
    except Exception as exc:  # offline: fall back to random init, loudly
        print(f"Could not load pretrained weights ({exc}); using random initialisation.")
        model = timm.create_model(cfg.model_name, pretrained=False, num_classes=2)
    if cfg.freeze_stem:
        for name, p in model.named_parameters():
            if name.split(".")[0] in ("conv1", "bn1", "layer1"):
                p.requires_grad = False
    return model


def _run_epoch(model, loader, crit, opt=None, max_steps: int | None = None) -> tuple[float, float, int]:
    train = opt is not None
    model.train(train)
    tot, correct, n, steps = 0.0, 0, 0, 0
    for x, y in loader:
        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = crit(logits, y)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        tot += float(loss.detach()) * len(y)
        correct += int((logits.argmax(1) == y).sum())
        n += len(y)
        steps += 1
        if max_steps is not None and steps >= max_steps:
            break
    return tot / max(n, 1), correct / max(n, 1), steps


def train_model(train: pd.DataFrame, val: pd.DataFrame, cfg: TrainConfig, verbose: bool = True
                ) -> tuple[nn.Module, pd.DataFrame, float]:
    """Fine-tune a pretrained classifier; early stopping on validation loss; returns the best model."""
    torch.set_num_threads(cfg.num_threads)
    set_seed(cfg.seed)
    ttf, etf = make_transforms(cfg)
    bs = min(cfg.batch_size, len(train))
    g = torch.Generator().manual_seed(cfg.seed)
    tl = DataLoader(ImageTable(train, ttf), batch_size=bs, shuffle=True, generator=g)
    vl = DataLoader(ImageTable(val, etf), batch_size=64)
    steps_per_epoch = math.ceil(len(train) / bs)
    epochs = max(cfg.max_epochs, math.ceil(cfg.min_steps / steps_per_epoch))
    model = create_classifier(cfg)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    # small training sets: evaluate (and early-stop) on "virtual epochs" of ~steps_per_eval steps
    eval_every = max(1, math.ceil(20 / steps_per_epoch)) if steps_per_epoch < 20 else 1
    best, best_state, bad, hist = float("inf"), None, 0, []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        trl, tra, _ = _run_epoch(model, tl, crit, opt)
        sched.step()
        if ep % eval_every and ep != epochs:
            continue
        vll, vla, _ = _run_epoch(model, vl, crit)
        hist.append({"epoch": ep, "train_loss": trl, "train_acc": tra, "val_loss": vll, "val_acc": vla})
        if verbose:
            print(f"  epoch {ep:3d}/{epochs}  train loss {trl:.3f} acc {tra:.3f}  "
                  f"val loss {vll:.3f} acc {vla:.3f}  ({time.time() - t0:.0f}s)")
        if vll < best - 1e-4:
            best, bad = vll, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                if verbose:
                    print("  early stopping")
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, pd.DataFrame(hist), time.time() - t0


@torch.no_grad()
def predict(model: nn.Module, frame: pd.DataFrame, cfg: TrainConfig, batch_size: int = 64) -> np.ndarray:
    """P(true) for each row of ``frame`` (column ``path`` or ``image``)."""
    torch.set_num_threads(cfg.num_threads)
    _, etf = make_transforms(cfg)
    model.eval()
    out = []
    for x, _ in DataLoader(ImageTable(frame, etf), batch_size=batch_size):
        out.append(model(x).softmax(1)[:, 1].numpy())
    return np.concatenate(out) if out else np.zeros(0)


def checkpoint_path(pattern: str, n: int | str = "full", seed: int = 0, augmentation: str = "rule_safe") -> Path:
    return CHECKPOINT_DIR / f"{pattern}_{augmentation}_n{n}_s{seed}.pt"


def save_checkpoint(path: Path, model: nn.Module, cfg: TrainConfig, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "config": asdict(cfg), "meta": meta}, path)


def load_checkpoint(path: Path) -> tuple[nn.Module, TrainConfig, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**ck["config"])
    model = create_classifier(cfg, pretrained=False)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
    model.eval()
    return model, cfg, ck["meta"]


# ---------------------------------------------------------------------------
# Minimal-edit test set
# ---------------------------------------------------------------------------

def _edited_rule(scene: pd.DataFrame, rule, edit: dict) -> bool:
    """Rule value after an edit, computed on the edited scene *table* (no rendering)."""
    s = scene.copy()
    i = s.index[s.id == edit["id"]][0]
    if edit["op"] == "recolor":
        s.at[i, "color"] = edit["color"]
    elif edit["op"] == "reshape":
        s.at[i, "shape"] = edit["shape"]
    elif edit["op"] == "remove":
        s = s.drop(index=i)
    return bool(rule(s))


def candidate_edits(scene: pd.DataFrame) -> list[dict]:
    out = []
    for r in scene.itertuples():
        out += [{"op": "recolor", "id": r.id, "color": c} for c in kt.COLORS if c != r.color]
        out += [{"op": "reshape", "id": r.id, "shape": s} for s in kt.SHAPES if s != r.shape]
    return out


def minimal_edit_set(frame: pd.DataFrame, pattern: str, per_image: int = 2, seed: int = 0,
                     verify: bool = True) -> pd.DataFrame:
    """Single-object edits (recolour or reshape one object) of each image in ``frame``.

    For each image, up to ``per_image`` edits that FLIP the ground-truth rule and up to
    ``per_image`` edits that KEEP it are drawn at random. Each edited image is re-parsed and the
    rule recomputed (``verify``); edits whose rendering does not give the intended rule value
    (overlap, parser disagreement) are dropped. Columns: image (array), base_path, source_label,
    edit, edit_type (recolor/reshape), effect (flip/keep), rule_before, label (rule after).
    """
    rule = kt.rule_of(pattern)
    rng = random.Random(seed)
    rows = []
    for r in frame.itertuples():
        img = kt.load_image(r.path)
        scene = kt.parse_scene(img)
        before = bool(rule(scene))
        cands = candidate_edits(scene)
        rng.shuffle(cands)
        got = {"flip": 0, "keep": 0}
        for e in cands:
            after = _edited_rule(scene, rule, e)
            effect = "flip" if after != before else "keep"
            if got[effect] >= per_image:
                continue
            try:
                new = kt.render_edit(img, scene, e)
            except kt.EditError:
                continue
            if verify and bool(rule(kt.parse_scene(new))) != after:
                continue
            got[effect] += 1
            rows.append({"image": new, "base_path": r.path, "source_label": r.source_label,
                         "edit": json.dumps(e), "edit_type": e["op"], "effect": effect,
                         "rule_before": int(before), "label": int(after)})
            if all(v >= per_image for v in got.values()):
                break
    return pd.DataFrame(rows)


def challenge1_part_edits(frame: pd.DataFrame, per_image: int = 1, seed: int = 0) -> pd.DataFrame:
    """challenge-nr-1 only: edits of TRUE images that violate exactly one part of the rule.

    * ``shape_only``  reshape one small object into the forbidden shape (the type of its big shape),
                      keeping its (allowed) colour -> colour evidence still says 'true';
    * ``colour_only`` recolour one small object into the forbidden colour, keeping its (allowed)
                      shape -> shape evidence still says 'true'.
    Both make the ground truth 'false'. A model that only checks colours fails the first kind.
    """
    rng = random.Random(seed)
    rows = []
    for r in frame[frame.source_label == "true"].itertuples():
        img = kt.load_image(r.path)
        scene = kt.parse_scene(img)
        bs = kt.big_shapes(scene)
        if not bs["complete"]:
            continue
        single = [(oid, ks[0]) for oid, ks in bs["assignment"].items() if len(ks) == 1]
        rng.shuffle(single)
        made = {"shape_only": 0, "colour_only": 0}
        for oid, kind in single:
            colour_bad = [c for c in kt.COLORS if c not in kt.ALLOWED_ON_BIG_SHAPE[kind][1]][0]
            for part, e in (("shape_only", {"op": "reshape", "id": oid, "shape": kind}),
                            ("colour_only", {"op": "recolor", "id": oid, "color": colour_bad})):
                if made[part] >= per_image:
                    continue
                try:
                    new = kt.render_edit(img, scene, e)
                except kt.EditError:
                    continue
                if kt.rule_challenge1(kt.parse_scene(new)):
                    continue
                made[part] += 1
                rows.append({"image": new, "base_path": r.path, "source_label": "true",
                             "edit": json.dumps(e), "edit_type": e["op"], "effect": part,
                             "rule_before": 1, "label": 0})
            if all(v >= per_image for v in made.values()):
                break
    return pd.DataFrame(rows)


def challenge1_dose_response(frame: pd.DataFrame, ks: Sequence[int] = (0, 1, 2, 4, 8, 16),
                             parts: Sequence[str] = ("colour", "shape"), seed: int = 0,
                             cache: bool = False) -> pd.DataFrame:
    """challenge-nr-1: violate the rule on k objects of each TRUE image, in one part only.

    ``colour``: recolour k objects into their big shape's forbidden colour (shapes stay allowed);
    ``shape``:  reshape k objects into their big shape's own type (colours stay allowed).
    The k objects are nested (the 2 edited objects include the 1), so curves are paired.
    For k >= 1 the ground truth is 'false'. Returns image, base_path, part, k, label.
    With ``cache`` the set is stored in (and read from) artifacts/challenge1_dose.pkl.
    """
    path = ARTIFACT_DIR / "challenge1_dose.pkl"
    if cache and path.exists():
        return load_cache(path)
    rng = random.Random(seed)
    rows = []
    for r in frame[frame.source_label == "true"].itertuples():
        img = kt.load_image(r.path)
        scene = kt.parse_scene(img)
        bs = kt.big_shapes(scene)
        if not bs["complete"]:
            continue
        single = [(oid, ks_[0]) for oid, ks_ in bs["assignment"].items() if len(ks_) == 1]
        rng.shuffle(single)
        for part in parts:
            chosen: list[dict] = []
            for oid, kind in single:
                if len(chosen) >= max(ks):
                    break
                if part == "colour":
                    e = {"op": "recolor", "id": oid,
                         "color": [c for c in kt.COLORS if c not in kt.ALLOWED_ON_BIG_SHAPE[kind][1]][0]}
                else:
                    e = {"op": "reshape", "id": oid, "shape": kind}
                if part == "shape":  # keep only reshapes that render without touching a neighbour
                    try:
                        kt.render_edit(img, scene, e)
                    except kt.EditError:
                        continue
                chosen.append(e)
            for k in ks:
                if k > len(chosen):
                    continue
                try:  # two neighbouring reshaped objects can still touch each other
                    new = img if k == 0 else kt.render_edit(img, scene, chosen[:k])
                except kt.EditError:
                    continue
                rows.append({"image": new, "base_path": r.path, "part": part, "k": k, "label": int(k == 0)})
    out = pd.DataFrame(rows)
    if cache:
        ARTIFACT_DIR.mkdir(exist_ok=True)
        save_cache(out, path)
    return out


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def accuracy_by(frame: pd.DataFrame, prob: np.ndarray, by: str | Sequence[str]) -> pd.DataFrame:
    f = frame.assign(pred=(prob >= 0.5).astype(int))
    f["correct"] = f["pred"] == f["label"]
    return (f.groupby(by).agg(n=("correct", "size"), accuracy=("correct", "mean"),
                              predicted_true=("pred", "mean")).round(3))


# ---------------------------------------------------------------------------
# Pre-session training run
# ---------------------------------------------------------------------------

ARTIFACT_DIR = HERE / "artifacts"   # derived images (edited test sets): never commit
CONTRAST_POOLS = {"challenge1": 40, "mystery": 60}   # pattern -> base figures per class (notebooks 04, 05)


def _parse_one(path: str) -> tuple[pd.Series, pd.DataFrame]:
    sc = kt.parse_scene(path)
    feats = kt.scene_features(sc)
    obj = pd.DataFrame(sc)
    obj.attrs = {}
    return feats, obj


def scene_tables(root: Path, pattern: str, workers: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(features, objects) for every image of a pattern, cached in artifacts/.

    ``features``: one row per image (``kt.scene_features`` + path, source_label, label).
    ``objects``: one row per parsed object (``kt.parse_scene`` columns + path).
    Parsing runs in parallel once (~1 min for 2,000 images) and is then read from the cache.
    Paths in the cache are relative to the dataset root, so the cache is portable."""
    fpath, opath = ARTIFACT_DIR / f"features_{pattern}.csv", ARTIFACT_DIR / f"objects_{pattern}.csv"
    table = kt.pattern_table(root, pattern)
    if fpath.exists() and opath.exists():
        feats, objs = pd.read_csv(fpath), pd.read_csv(opath)
    else:
        from concurrent.futures import ProcessPoolExecutor
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        paths = [str(p) for p in table.path]
        with ProcessPoolExecutor(max_workers=workers or default_threads(8), mp_context=_spawn()) as ex:
            res = list(ex.map(_parse_one, paths, chunksize=16))
        rel = [str(Path(p).relative_to(root)) for p in paths]
        feats = pd.DataFrame([r[0] for r in res])
        feats.insert(0, "rel_path", rel)
        objs = pd.concat([r[1].assign(rel_path=rp) for r, rp in zip(res, rel)], ignore_index=True)
        ARTIFACT_DIR.mkdir(exist_ok=True)
        feats.to_csv(fpath, index=False)
        objs.to_csv(opath, index=False)
    rel = [str(Path(p).relative_to(root)) for p in table.path]
    feats = table.assign(rel_path=rel).merge(feats, on="rel_path", how="left")
    objs = objs.merge(table.assign(rel_path=rel)[["rel_path", "path"]], on="rel_path", how="left")
    return feats, objs


def _fit_one(key: tuple) -> dict:
    return kt._fits_cached(*key)


def load_big_shape_fits(scenes: Sequence[pd.DataFrame], name: str = "challenge1") -> None:
    """Fill ``kt.FIT_STORE`` for these scenes from artifacts/fits_<name>.pkl, computing (in
    parallel) and saving any that are missing."""
    import pickle
    path = ARTIFACT_DIR / f"fits_{name}.pkl"
    store = pickle.loads(path.read_bytes()) if path.exists() else {}
    keys = [kt.fit_key(s) for s in scenes]
    missing = list({k for k in keys if k not in store})
    if missing:
        from concurrent.futures import ProcessPoolExecutor
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        with ProcessPoolExecutor(max_workers=default_threads(8), mp_context=_spawn()) as ex:
            store.update(zip(missing, ex.map(_fit_one, missing, chunksize=8)))
        ARTIFACT_DIR.mkdir(exist_ok=True)
        path.write_bytes(pickle.dumps(store))
    kt.FIT_STORE.update(store)


def cached_scenes(root: Path, pattern: str) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """(features, scenes): every image of a pattern with its parsed scene table, from the
    ``scene_tables`` cache (no pixel data: fine for rules, features and hypotheses; for
    ``render_edit`` parse the image itself)."""
    feats, objs = scene_tables(root, pattern)
    cols = [c for c in kt.SCENE_COLUMNS if c in objs.columns]
    groups = {k: g[cols].reset_index(drop=True) for k, g in objs.groupby("rel_path", sort=False)}
    empty = pd.DataFrame(columns=cols)
    scenes = [groups.get(r, empty) for r in feats.rel_path]
    if pattern == "challenge1":
        load_big_shape_fits(scenes)
    return feats, scenes


def test_frame(root: Path, pattern: str) -> pd.DataFrame:
    """The test split the pattern's checkpoint was evaluated on (same sampling and split as train_all)."""
    used, _ = binary_table(root, pattern)
    return split_table(used)[2]


def scenes_for(root: Path, pattern: str, n: int | None = None, seed: int = 0,
               exclude: Sequence[str] = (), paths: Sequence[str] | None = None
               ) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """(frame, scenes) for up to ``n`` images of a pattern (balanced by label), leaving out the
    paths in ``exclude`` and, if ``paths`` is given, keeping only those. Uses the artifacts/ cache
    when it exists (``kandinsky_model.py prepare``); otherwise parses only the sampled images, in parallel."""
    fpath = ARTIFACT_DIR / f"features_{pattern}.csv"
    if fpath.exists():
        feats, scenes = cached_scenes(root, pattern)
        frame = feats.assign(_i=range(len(feats)))
    else:
        frame = kt.pattern_table(root, pattern).assign(_i=-1)
    frame = frame[~frame.path.isin(set(map(str, exclude)))]
    if paths is not None:
        frame = frame[frame.path.isin(set(map(str, paths)))]
    if n is not None and n < len(frame):
        k = n // frame.label.nunique()
        frame = pd.concat([g.sample(n=min(len(g), k), random_state=seed) for _, g in frame.groupby("label")])
    frame = frame.reset_index(drop=True)
    if fpath.exists():
        sc = [scenes[i] for i in frame._i]
    else:
        from concurrent.futures import ProcessPoolExecutor
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        with ProcessPoolExecutor(max_workers=default_threads(8), mp_context=_spawn()) as ex:
            sc = [r[1] for r in ex.map(_parse_one, frame.path.tolist(), chunksize=8)]
        if pattern == "challenge1":
            load_big_shape_fits(sc)
    cols = ["path", "file", "source_label", "label"]
    return frame[cols], sc


def edit_sets(pattern: str, test: pd.DataFrame, n_images: int = 100, seed: int = 0,
              cache: bool = True) -> pd.DataFrame:
    """Minimal-edit test set for a pattern (cached in artifacts/ when ``cache``). For challenge1
    the one-part edits (shape_only / colour_only) are appended."""
    path = ARTIFACT_DIR / f"{pattern}_edits.pkl"
    if cache and path.exists():
        return load_cache(path)
    base = pd.concat([d.sample(n=min(len(d), max(1, round(n_images * len(d) / len(test)))), random_state=seed)
                      for _, d in test.groupby("source_label")])
    parts = [minimal_edit_set(base, pattern, per_image=2, seed=seed)]
    if pattern == "challenge1":
        parts.append(challenge1_part_edits(base, per_image=1, seed=seed))
    edits = pd.concat(parts, ignore_index=True)
    if cache:
        ARTIFACT_DIR.mkdir(exist_ok=True)
        save_cache(edits, path)
    return edits


def _encode_images(frame: pd.DataFrame) -> pd.DataFrame:
    """PNG-encode the ``image`` column (lossless; ~100x smaller than raw arrays)."""
    import cv2
    out = frame.copy()
    out["image"] = [cv2.imencode(".png", im[..., ::-1])[1].tobytes() for im in frame["image"]]
    return out


def _plain(v):
    """A cell value as a plain Python object (no numpy / pandas types), for version-independent caches."""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, pd.DataFrame):
        return {"__frame__": True, "columns": list(map(str, v.columns)),
                "data": {str(c): [_plain(x) for x in v[c].tolist()] for c in v.columns}}
    return v


def save_cache(frame: pd.DataFrame, path: Path) -> None:
    """Pickle a table (images PNG-encoded) as plain Python lists, so that it loads with any pandas
    and numpy version (a pandas pickle from pandas 3 cannot be read by pandas 2)."""
    import pickle
    f = _encode_images(frame)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps({"__portable__": 1, "columns": list(map(str, f.columns)),
                                   "data": {str(c): [_plain(x) for x in f[c].tolist()] for c in f.columns}}))


def load_cache(path: Path) -> pd.DataFrame:
    """Inverse of ``save_cache`` (images decoded, image paths relocated to this machine's data)."""
    import pickle
    obj = pickle.loads(path.read_bytes())
    if isinstance(obj, dict) and obj.get("__portable__"):
        def unplain(v):
            return pd.DataFrame(v["data"], columns=v["columns"]) if isinstance(v, dict) and v.get("__frame__") else v
        frame = pd.DataFrame({c: [unplain(x) for x in obj["data"][c]] for c in obj["columns"]}, columns=obj["columns"])
    else:   # older cache: a pandas pickle (only loads with a compatible pandas)
        frame = obj
    return _decode_images(frame)


def _relocate(path):
    """Cached tables store absolute image paths of the machine that built them; point them at this
    machine's copy of the dataset (everything after 'dat-kandinsky-patterns/')."""
    if not isinstance(path, str) or "dat-kandinsky-patterns/" not in path:
        return path
    return str(kt.default_data_dir() / "dat-kandinsky-patterns" / path.split("dat-kandinsky-patterns/", 1)[1])


def _decode_images(frame: pd.DataFrame) -> pd.DataFrame:
    import cv2
    frame = frame.copy()
    for col in ("base_path", "path"):
        if col in frame:
            frame[col] = frame[col].map(_relocate)
    if len(frame) and isinstance(frame["image"].iloc[0], np.ndarray):
        return frame
    out = frame.copy()
    out["image"] = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy()
                    for b in frame["image"]]
    return out


def evaluate_model(model: nn.Module, cfg: TrainConfig, test: pd.DataFrame, pool: pd.DataFrame,
                   edits: pd.DataFrame) -> dict:
    """Flat metrics row: test accuracy (overall and per source folder), unused-pool accuracy,
    minimal-edit accuracy per effect (flip / keep / shape_only / colour_only)."""
    row: dict[str, float] = {}
    p = predict(model, test, cfg)
    row["test_acc"] = float(((p >= 0.5) == test.label).mean())
    for src, g in accuracy_by(test, p, "source_label").iterrows():
        row[f"test_acc_{src}"] = float(g["accuracy"])
    if len(pool):
        pp = predict(model, pool, cfg)
        for src, g in accuracy_by(pool, pp, "source_label").iterrows():
            row[f"pool_acc_{src}"] = float(g["accuracy"])
    if len(edits):
        pe = predict(model, edits, cfg)
        for eff, g in accuracy_by(edits, pe, "effect").iterrows():
            row[f"edit_acc_{eff}"] = float(g["accuracy"])
    return row


def train_all(patterns: Sequence[str], fast: bool = False) -> None:
    """Train every checkpoint the notebooks load, and log metrics to checkpoints/training_log.csv."""
    root = kt.ensure_dataset()
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    log_path = CHECKPOINT_DIR / "training_log.csv"
    for pattern in patterns:
        used, pool = binary_table(root, pattern)
        tr, va, te = split_table(used)
        splits = {"train": tr.path.tolist(), "val": va.path.tolist(), "test": te.path.tolist(),
                  "pool": pool.path.tolist()}
        (CHECKPOINT_DIR / f"{pattern}_splits.json").write_text(
            json.dumps({k: [str(Path(p).relative_to(root)) for p in v] for k, v in splits.items()}))
        t0 = time.time()
        edits = edit_sets(pattern, te, n_images=8 if fast else 100)
        print(f"[{pattern}] minimal-edit set: {len(edits)} images ({time.time() - t0:.0f}s)")
        runs: list[tuple[Any, int, str]] = [("full", 0, "rule_safe")]
        derived = pattern in kt.DERIVED
        if pattern == "challenge1":
            runs.append(("full", 0, "colleague"))
            runs.append(("full20ep", 0, "rule_safe"))   # "does it just need more training?"
        for n in ([] if derived else LEARNING_CURVE_N):
            if n < len(tr):
                runs += [(n, s, "rule_safe") for s in LEARNING_CURVE_SEEDS]
        if fast:
            runs = runs[:1]
        for n, seed, aug in runs:
            path = checkpoint_path(pattern, n, seed, aug)
            if path.exists():
                print(f"[{pattern}] {path.name} exists, skipping")
                continue
            cfg = TrainConfig(seed=seed, augmentation=aug)
            if n == "full20ep":
                cfg.max_epochs, cfg.patience = 20, 5
            if fast:
                cfg.max_epochs, cfg.min_steps = 1, 2
            sub = subsample_train(tr, None if str(n).startswith("full") else int(n), seed)
            print(f"[{pattern}] training n={n} (actual {len(sub)}) seed={seed} aug={aug}")
            model, hist, secs = train_model(sub, va, cfg)
            metrics = evaluate_model(model, cfg, te, pool if str(n).startswith("full") else pool.iloc[0:0], edits)
            meta = {"pattern": pattern, "n": str(n), "n_train": len(sub), "seed": seed, "augmentation": aug,
                    "epochs_run": int(hist["epoch"].max()), "train_seconds": round(secs, 1), **metrics,
                    "dataset_commit": kt.DATASET_COMMIT}
            save_checkpoint(path, model, cfg, {**meta, "history": hist.to_dict("records")})
            old = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
            pd.concat([old, pd.DataFrame([meta])]).to_csv(log_path, index=False)
            print(f"[{pattern}] n={n} seed={seed} aug={aug}: " +
                  ", ".join(f"{k} {v:.3f}" for k, v in metrics.items()) + f" ({secs:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train-all")
    t.add_argument("--patterns", nargs="*", default=TRAIN_PATTERNS)
    t.add_argument("--fast", action="store_true", help="1-epoch smoke run")
    sub.add_parser("prepare", help="parse every image once and cache scene tables (artifacts/)")
    a = ap.parse_args()
    if a.cmd == "train-all":
        train_all(a.patterns, a.fast)
    elif a.cmd == "prepare":
        root = kt.ensure_dataset()
        for p in ["onered", "onetriangle", "twopairs", "challenge1"]:
            t0 = time.time()
            cached_scenes(root, p)
            print(f"{p}: scene tables cached ({time.time() - t0:.0f}s)")
        import kandinsky_rules as kr
        for p, n in CONTRAST_POOLS.items():
            t0 = time.time()
            pool_ = kr.contrast_pool(p, test_frame(root, p), n_images=n, cache=True)
            print(f"{p}: {len(pool_)} contrast figures cached ({time.time() - t0:.0f}s)")
