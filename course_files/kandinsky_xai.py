"""Explanation methods for the Kandinsky session, and measurements of whether they are right.

Kandinsky figures come with a parser (``kandinsky_tools.parse_scene``) that tells us where every
object is. That turns "does this heatmap look plausible?" into questions with numbers:

* ``relevance_mass``     what share of the attribution falls on the objects the rule is about?
* ``deletion_curve``     does removing the objects an explanation ranks highest change the prediction most?
* ``randomize_cascade``  does the explanation change when the model's weights are destroyed?
                         (Adebayo et al. 2018, "Sanity checks for saliency maps")
* ``object_shapley``     exact Shapley values (and pairwise interactions) over objects, not pixels.

Pixel methods: Grad-CAM (pytorch-grad-cam), DeepLIFT (Captum), LIME (lime), SHAP (shap).
All maps are returned at the model's input resolution (224 x 224) and explain the logit of the
class "true" unless stated otherwise. "Removing" an object always means painting it with the
background colour, as the generator would have drawn the figure without it.
"""
from __future__ import annotations

import copy
import itertools
import math
from typing import Callable, Sequence

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy.stats import spearmanr

import kandinsky_model as km
import kandinsky_tools as kt

SIZE = 224
METHOD_COLORS = {"Grad-CAM": "#1f77b4", "DeepLIFT": "#ff7f0e", "LIME (pixels)": "#2ca02c",
                 "SHAP (pixels)": "#d62728", "LIME (objects)": "#9467bd", "Shapley (objects)": "#8c564b",
                 "edge detector": "#7f7f7f"}


# ---------------------------------------------------------------------------
# Model I/O
# ---------------------------------------------------------------------------

def resize_image(image: np.ndarray, size: int = SIZE) -> np.ndarray:
    """The image as the model sees it (bilinear, antialiased, like the eval transform)."""
    if image.shape[:2] == (size, size):
        return image
    return np.asarray(Image.fromarray(image).resize((size, size), Image.BILINEAR))


def to_tensor(images: Sequence[np.ndarray], cfg: km.TrainConfig) -> torch.Tensor:
    _, etf = km.make_transforms(cfg)
    return torch.stack([etf(Image.fromarray(np.asarray(im, dtype=np.uint8))) for im in images])


@torch.no_grad()
def log_odds(model: nn.Module, cfg: km.TrainConfig, images: Sequence[np.ndarray], batch: int = 64) -> np.ndarray:
    """logit(true) - logit(false) for each image (the quantity Shapley values decompose)."""
    model.eval()
    out = []
    for i in range(0, len(images), batch):
        z = model(to_tensor(images[i:i + batch], cfg))
        out.append((z[:, 1] - z[:, 0]).numpy())
    return np.concatenate(out) if out else np.zeros(0)


def prob_true(model: nn.Module, cfg: km.TrainConfig, images: Sequence[np.ndarray]) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-log_odds(model, cfg, images)))


def prepare_for_attribution(model: nn.Module) -> nn.Module:
    """DeepLIFT needs non-inplace ReLUs (timm uses inplace ones); harmless for everything else."""
    for m in model.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False
    model.eval()
    return model


def background_image(image: np.ndarray) -> np.ndarray:
    """A figure with every object removed: the image filled with its background colour."""
    bg = kt.background_color(image).astype(np.uint8)
    return np.broadcast_to(bg, image.shape).copy()


# ---------------------------------------------------------------------------
# Object masks at model resolution
# ---------------------------------------------------------------------------

def masks_224(scene: pd.DataFrame, size: int = SIZE) -> dict[int, np.ndarray]:
    """Object masks (grown over the antialiased rim) downscaled to the model's resolution."""
    out = {}
    for oid, m in kt.object_masks(scene, grow=2).items():
        out[oid] = cv2.resize(m.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA) > 0.2
    return out


def segment_map(scene: pd.DataFrame, size: int = SIZE) -> np.ndarray:
    """int map at model resolution: 0 = background, k = object id k (ids are 1..n)."""
    seg = np.zeros((size, size), np.int32)
    for oid, m in masks_224(scene, size).items():
        seg[m] = oid
    return seg


def relevant_objects(pattern: str, scene: pd.DataFrame) -> list[int]:
    """Ids of the objects the ground-truth rule is about (empty when the rule names none)."""
    s = scene
    if pattern in ("onered", "has_red", "two_red"):
        sel = s.color == "red"
    elif pattern == "onetriangle":
        sel = s["shape"] == "triangle"
    elif pattern == "identical_pair":
        sel = s.duplicated(["color", "shape"], keep=False)
    elif pattern == "twopairs":
        counts = s["shape"].map(s["shape"].value_counts())
        sel = counts.isin([2, 4])
    else:
        return []
    return [int(i) for i in s.loc[sel, "id"]]


# ---------------------------------------------------------------------------
# Pixel attribution methods (all return a 224 x 224 float map)
# ---------------------------------------------------------------------------

def gradcam_map(model: nn.Module, cfg: km.TrainConfig, image: np.ndarray, target: int = 1) -> np.ndarray:
    """Grad-CAM on the last residual block (7 x 7 feature map, upsampled; scaled to [0, 1])."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    x = to_tensor([image], cfg)
    with GradCAM(model=model, target_layers=[model.layer4[-1]]) as cam:
        return cam(input_tensor=x, targets=[ClassifierOutputTarget(target)])[0].astype(np.float32)


def deeplift_map(model: nn.Module, cfg: km.TrainConfig, image: np.ndarray, target: int = 1) -> np.ndarray:
    """DeepLIFT (Captum, rescale rule) against the empty-figure baseline; summed over colour channels.
    Signed: positive = evidence for ``target`` relative to an empty figure."""
    from captum.attr import DeepLift
    prepare_for_attribution(model)
    x = to_tensor([image], cfg)
    base = to_tensor([background_image(resize_image(image))], cfg)
    a = DeepLift(model).attribute(x, baselines=base, target=target)
    return a.sum(1)[0].detach().numpy()


def _prob_fn(model, cfg):
    def f(batch: np.ndarray) -> np.ndarray:
        p = prob_true(model, cfg, [np.clip(b, 0, 255).astype(np.uint8) for b in batch])
        return np.stack([1 - p, p], 1)
    return f


def lime_pixel_map(model: nn.Module, cfg: km.TrainConfig, image: np.ndarray, num_samples: int = 300,
                   seed: int = 0, target: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """LIME with its default kind of segmentation (quickshift superpixels); hidden superpixels are
    painted with the background colour. Returns (weight map, superpixel map)."""
    from lime import lime_image
    from lime.wrappers.scikit_image import SegmentationAlgorithm
    lime_image.tqdm = lambda it, **_: it   # this lime version always draws a progress bar
    im = resize_image(image)
    seg_fn = SegmentationAlgorithm("quickshift", kernel_size=4, max_dist=200, ratio=0.2, random_seed=seed)
    exp = lime_image.LimeImageExplainer(random_state=seed).explain_instance(
        im, _prob_fn(model, cfg), labels=(target,), top_labels=None, hide_color=tuple(kt.background_color(im)),
        num_samples=num_samples, segmentation_fn=seg_fn, batch_size=50)
    w = np.zeros(exp.segments.max() + 1, np.float32)
    for k, v in exp.local_exp[target]:
        w[k] = v
    return w[exp.segments], exp.segments


def shap_pixel_map(model: nn.Module, cfg: km.TrainConfig, image: np.ndarray, max_evals: int = 300,
                   target: int = 1) -> np.ndarray:
    """SHAP partition explainer on pixels; masked regions are painted with the background colour.
    Explains the log-odds of ``target``; summed over colour channels."""
    import shap
    im = resize_image(image).astype(np.float32)
    mask_value = background_image(im.astype(np.uint8)).astype(np.float32)
    masker = shap.maskers.Image(mask_value, im.shape)
    sign = 1.0 if target == 1 else -1.0
    f = lambda b: sign * log_odds(model, cfg, [np.clip(x, 0, 255).astype(np.uint8) for x in b])
    sv = shap.Explainer(f, masker)(im[None], max_evals=max_evals, batch_size=64, silent=True)
    return np.asarray(sv.values[0]).sum(-1).astype(np.float32)


def edge_map(image: np.ndarray) -> np.ndarray:
    """Not an explanation: Sobel edge magnitude of the image. A control: it highlights objects
    without ever looking at the model."""
    g = cv2.cvtColor(resize_image(image), cv2.COLOR_RGB2GRAY).astype(np.float32)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


PIXEL_METHODS: dict[str, Callable] = {
    "Grad-CAM": lambda m, c, im, **k: gradcam_map(m, c, im),
    "DeepLIFT": lambda m, c, im, **k: deeplift_map(m, c, im),
    "LIME (pixels)": lambda m, c, im, num_samples=300, **k: lime_pixel_map(m, c, im, num_samples)[0],
    "SHAP (pixels)": lambda m, c, im, num_samples=300, **k: shap_pixel_map(m, c, im, num_samples),
}


# ---------------------------------------------------------------------------
# Object-level methods
# ---------------------------------------------------------------------------

def remove_objects(image: np.ndarray, scene: pd.DataFrame, ids: Sequence[int]) -> np.ndarray:
    return kt.render_edit(image, scene, [{"op": "remove", "id": int(i)} for i in ids]) if len(ids) else image.copy()


def object_shapley(model: nn.Module, cfg: km.TrainConfig, image: np.ndarray, scene: pd.DataFrame,
                   max_objects: int = 8) -> dict:
    """Exact Shapley values of the objects for the log-odds of 'true', plus the pairwise Shapley
    interaction index. The 'players' are the objects; a coalition S is the figure with every object
    outside S removed (2^n images: 16 for four objects).

    Returns {"phi": Series id -> value, "interaction": DataFrame id x id, "v_full", "v_empty"}.
    Efficiency holds by construction: phi.sum() == v_full - v_empty.
    """
    ids = [int(i) for i in scene["id"]]
    n = len(ids)
    if n > max_objects:
        raise ValueError(f"{n} objects: 2^{n} coalitions is too many for exact Shapley values")
    masks = list(range(1 << n))
    imgs = [remove_objects(image, scene, [ids[k] for k in range(n) if not (m >> k) & 1]) for m in masks]
    v = log_odds(model, cfg, imgs)
    fact = [math.factorial(k) for k in range(n + 1)]
    phi = np.zeros(n)
    inter = np.zeros((n, n))
    for m in masks:
        s = bin(m).count("1")
        for i in range(n):
            if (m >> i) & 1:
                continue
            phi[i] += fact[s] * fact[n - s - 1] / fact[n] * (v[m | 1 << i] - v[m])
            for j in range(i + 1, n):
                if (m >> j) & 1:
                    continue
                w = fact[s] * fact[n - s - 2] / fact[n - 1]
                d = v[m | 1 << i | 1 << j] - v[m | 1 << i] - v[m | 1 << j] + v[m]
                inter[i, j] += w * d
                inter[j, i] += w * d
    return {"phi": pd.Series(phi, index=ids, name="shapley"),
            "interaction": pd.DataFrame(inter, index=ids, columns=ids),
            "v_full": float(v[-1]), "v_empty": float(v[0]), "values": v}


def object_lime(model: nn.Module, cfg: km.TrainConfig, image: np.ndarray, scene: pd.DataFrame,
                num_samples: int = 300, seed: int = 0, target: int = 1) -> pd.Series:
    """LIME with the parser's objects as segments instead of superpixels (same library, same
    sampling and kernel; only the segmentation changes). Returns weight per object id."""
    from lime import lime_image
    lime_image.tqdm = lambda it, **_: it
    im = resize_image(image)
    seg = segment_map(scene)
    exp = lime_image.LimeImageExplainer(random_state=seed).explain_instance(
        im, _prob_fn(model, cfg), labels=(target,), top_labels=None, hide_color=tuple(kt.background_color(im)),
        num_samples=num_samples, segmentation_fn=lambda _: seg, batch_size=50)
    w = dict(exp.local_exp[target])
    return pd.Series({int(i): float(w.get(int(i), 0.0)) for i in scene["id"]}, name="lime_objects")


def object_lime_sparse(model: nn.Module, cfg: km.TrainConfig, image: np.ndarray, scene: pd.DataFrame,
                       num_samples: int = 300, p_remove: float = 0.1, seed: int = 0,
                       kernel_width: float = 0.25) -> pd.Series:
    """A LIME-style local linear surrogate over objects with SPARSE perturbations: each sample removes
    every object independently with probability ``p_remove`` (LIME's image explainer uses 1/2, which
    on a 40-object figure removes ~20 objects per sample and leaves the data distribution). Fits a
    weighted ridge regression of the log-odds of 'true' on the object indicators, with LIME's
    exponential kernel on cosine distance. Negative weight = the object's presence pushes towards 'false'."""
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(seed)
    ids = [int(i) for i in scene["id"]]
    seg = segment_map(scene)
    im = resize_image(image)
    bg = kt.background_color(im)
    Z = (rng.random((num_samples, len(ids))) >= p_remove).astype(np.float32)
    Z[0] = 1
    imgs = []
    for z in Z:
        out = im.copy()
        off = np.isin(seg, [ids[k] for k in np.nonzero(z == 0)[0]])
        out[off] = bg
        imgs.append(out)
    y = log_odds(model, cfg, imgs)
    d = 1 - (Z @ np.ones(len(ids))) / (np.linalg.norm(Z, axis=1) * math.sqrt(len(ids)) + 1e-12)
    w = np.sqrt(np.exp(-(d ** 2) / kernel_width ** 2))
    reg = Ridge(alpha=1.0).fit(Z, y, sample_weight=w)
    return pd.Series(reg.coef_, index=ids, name="lime_sparse")


# ---------------------------------------------------------------------------
# Measuring explanations against the parser
# ---------------------------------------------------------------------------

def object_scores(attr: np.ndarray, scene: pd.DataFrame, positive: bool = True) -> pd.Series:
    """Pixel attribution summed inside each object (positive part only by default)."""
    a = np.clip(attr, 0, None) if positive else attr
    return pd.Series({oid: float(a[m].sum()) for oid, m in masks_224(scene).items()}, name="score")


def relevance_mass(attr: np.ndarray, scene: pd.DataFrame, relevant: Sequence[int], positive: bool = True) -> dict:
    """Share of the (positive) attribution on rule-relevant objects, other objects and background,
    next to the share of the image AREA each region covers. An explanation that ignores the rule
    still puts mass on relevant objects in proportion to their area, so compare mass with area."""
    a = np.clip(attr, 0, None) if positive else np.abs(attr)
    ms = masks_224(scene)
    rel = np.zeros((SIZE, SIZE), bool)
    oth = np.zeros((SIZE, SIZE), bool)
    for oid, m in ms.items():
        (rel if oid in set(relevant) else oth)[...] |= m
    oth &= ~rel
    bg = ~(rel | oth)
    tot = float(a.sum()) or 1.0
    return {"mass_relevant": a[rel].sum() / tot, "mass_other": a[oth].sum() / tot,
            "mass_background": a[bg].sum() / tot, "area_relevant": rel.mean(), "area_other": oth.mean(),
            "area_background": bg.mean()}


def deletion_curve(model: nn.Module, cfg: km.TrainConfig, image: np.ndarray, scene: pd.DataFrame,
                   order: Sequence[int]) -> np.ndarray:
    """P(true) after removing the first k objects of ``order``, for k = 0 .. len(order)."""
    imgs = [remove_objects(image, scene, list(order[:k])) for k in range(len(order) + 1)]
    return prob_true(model, cfg, imgs)


def deletion_auc(curve: np.ndarray) -> float:
    """Mean of the deletion curve over k = 0..n (lower = the ranking found what drives P(true))."""
    return float(np.mean(curve))


def random_deletion(model, cfg, image, scene, n_perm: int = 5, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ids = [int(i) for i in scene["id"]]
    return np.mean([deletion_curve(model, cfg, image, scene, list(rng.permutation(ids))) for _ in range(n_perm)], 0)


def deletion_from_coalitions(sh: dict, order: Sequence[int]) -> np.ndarray:
    """Deletion curve (P(true) after removing the first k objects of ``order``) read off the 2^n
    coalition values computed by ``object_shapley``: no extra forward passes."""
    ids = list(sh["phi"].index)
    full = (1 << len(ids)) - 1
    m, out = full, [sh["values"][full]]
    for oid in order:
        m &= ~(1 << ids.index(int(oid)))
        out.append(sh["values"][m])
    return 1.0 / (1.0 + np.exp(-np.array(out)))


def mean_random_deletion(sh: dict) -> np.ndarray:
    """Deletion curve averaged over every removal order (exact, from the coalition values)."""
    ids = list(sh["phi"].index)
    return np.mean([deletion_from_coalitions(sh, p) for p in itertools.permutations(ids)], 0)


def evaluate_image(model: nn.Module, cfg: km.TrainConfig, image: np.ndarray, scene: pd.DataFrame,
                   relevant: Sequence[int], slow: bool = True, num_samples: int = 200,
                   lime_object_samples: int = 64) -> tuple[pd.DataFrame, dict, dict]:
    """Every method on one (few-object) figure, measured against the parser.

    Returns (rows, maps, shapley). One row per method with
      rel_share      share of the method's positive evidence for 'true' that lies on rule-relevant
                     objects, among all objects (background excluded, so pixel and object methods
                     are comparable);
      area_share     the share a method would get by spreading evidence evenly over object area;
      mass_background share of positive pixel evidence on the background (pixel methods only);
      top_relevant   1 if the object ranked first is rule-relevant;
      deletion_auc   mean P(true) while removing objects in the method's order (lower = better at
                     finding what drives the prediction).
    Reference rows: 'rule (oracle)' removes relevant objects first; 'random order' averages all orders.
    """
    ms = masks_224(scene)
    rel = set(int(r) for r in relevant)
    area = {oid: float(m.sum()) for oid, m in ms.items()}
    area_share = sum(a for o, a in area.items() if o in rel) / max(sum(area.values()), 1.0)
    sh = object_shapley(model, cfg, image, scene)
    maps = {"Grad-CAM": gradcam_map(model, cfg, image), "DeepLIFT": deeplift_map(model, cfg, image),
            "edge detector": edge_map(image)}
    if slow:
        maps["LIME (pixels)"] = lime_pixel_map(model, cfg, image, num_samples)[0]
        maps["SHAP (pixels)"] = shap_pixel_map(model, cfg, image, num_samples)
    scores = {k: object_scores(v, scene) for k, v in maps.items()}
    scores["Shapley (objects)"] = sh["phi"]
    scores["LIME (objects)"] = object_lime(model, cfg, image, scene, lime_object_samples)
    rows = []
    for name, sc in scores.items():
        pos = sc.clip(lower=0)
        tot = float(pos.sum())
        row = {"method": name, "rel_share": float(pos[pos.index.isin(rel)].sum()) / tot if tot > 0 else np.nan,
               "area_share": area_share, "top_relevant": float(int(sc.idxmax()) in rel),
               "deletion_auc": deletion_auc(deletion_from_coalitions(sh, list(sc.sort_values(ascending=False).index))),
               "curve": deletion_from_coalitions(sh, list(sc.sort_values(ascending=False).index))}
        if name in maps:
            row["mass_background"] = relevance_mass(maps[name], scene, list(rel))["mass_background"]
        rows.append(row)
    oracle = [o for o in sh["phi"].index if o in rel] + [o for o in sh["phi"].index if o not in rel]
    for name, curve in (("rule (oracle)", deletion_from_coalitions(sh, oracle)), ("random order", mean_random_deletion(sh))):
        rows.append({"method": name, "deletion_auc": deletion_auc(curve), "area_share": area_share, "curve": curve})
    return pd.DataFrame(rows), maps, sh


# ---------------------------------------------------------------------------
# Sanity check: cascading model randomisation (Adebayo et al. 2018)
# ---------------------------------------------------------------------------

RANDOMIZATION_STAGES = ("fc", "layer4", "layer3", "layer2", "layer1", "conv1")


def randomize_cascade(model: nn.Module, stages: Sequence[str] = RANDOMIZATION_STAGES, seed: int = 0
                      ) -> list[tuple[str, nn.Module]]:
    """Copies of the model with the weights re-initialised from the top down, cumulatively:
    [("trained", model), ("fc", ...), ("fc + layer4", ...), ...]. ``conv1`` includes ``bn1``."""
    torch.manual_seed(seed)
    out = [("trained", model)]
    m = copy.deepcopy(model)
    done = []
    for st in stages:
        mods = [getattr(m, st)] + ([m.bn1] if st == "conv1" else [])
        for mod in mods:
            for sub in mod.modules():
                if hasattr(sub, "reset_parameters"):
                    sub.reset_parameters()
                if isinstance(sub, nn.BatchNorm2d):
                    sub.reset_running_stats()
        done.append(st)
        out.append((" + ".join(done) if len(done) <= 2 else f"fc ... {st}", prepare_for_attribution(copy.deepcopy(m))))
    return out


def rank_similarity(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Spearman rank correlation of the absolute maps (as in Adebayo et al.).

    ``mask`` restricts the comparison to some pixels, e.g. the objects. This matters here: ~80% of
    a Kandinsky figure is flat background, where several methods are exactly zero by construction,
    and those shared zeros alone make two maps look 'similar'."""
    a, b = np.abs(a), np.abs(b)
    if mask is not None:
        a, b = a[mask], b[mask]
    return float(spearmanr(a.ravel(), b.ravel()).correlation)


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def show_maps(image: np.ndarray, maps: dict[str, np.ndarray], scene: pd.DataFrame | None = None,
              relevant: Sequence[int] = (), title: str | None = None, signed: bool = True):
    """Image + one panel per map. Signed maps: red = for 'true', blue = against. Rule-relevant
    objects are outlined in green when a scene is given."""
    import matplotlib.pyplot as plt
    n = len(maps) + 1
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.8))
    im = resize_image(image)
    axes[0].imshow(im)
    axes[0].set_title("image" if title is None else title, fontsize=9)
    outline = None
    if scene is not None and len(relevant):
        ms = masks_224(scene)
        outline = np.zeros((SIZE, SIZE), np.uint8)
        for r in relevant:
            outline |= ms[r].astype(np.uint8)
    for ax, (name, m) in zip(axes[1:], maps.items()):
        ax.imshow(im, alpha=0.35)
        if signed and m.min() < 0:
            v = np.abs(m).max() or 1.0
            ax.imshow(m, cmap="bwr", vmin=-v, vmax=v, alpha=0.75)
        else:
            ax.imshow(m, cmap="magma", alpha=0.75)
        if outline is not None:
            ax.contour(outline, levels=[0.5], colors="lime", linewidths=1.2)
        ax.set_title(name, fontsize=9)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def show_object_values(image: np.ndarray, scene: pd.DataFrame, values: pd.Series, title: str = "",
                       ax=None, fmt: str = "{:+.2f}"):
    """Write a value next to every object (e.g. Shapley values)."""
    import matplotlib.pyplot as plt
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(3.4, 3.4))
    im = resize_image(image)
    ax.imshow(im)
    s = SIZE / scene.attrs["meta"].image_shape[1] if "meta" in scene.attrs else SIZE / 600
    for r in scene.itertuples():
        v = values.get(int(r.id), np.nan)
        ax.text(r.cx * s, r.cy * s, fmt.format(v), ha="center", va="center", fontsize=8, color="black",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.8, lw=0))
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    if own:
        plt.show()
