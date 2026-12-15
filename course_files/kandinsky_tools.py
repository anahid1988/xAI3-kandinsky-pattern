"""Shared tools for the Kandinsky Patterns XAI session.

The notebooks import this module; core logic lives here, not in notebook cells.

Contents
--------
* Data access      : ``ensure_dataset``, ``pattern_table``, ``load_image``
* Scene parsing    : ``parse_scene`` (OpenCV, no learned model)
* Interventions    : ``render_edit`` (remove / recolour / reshape / move / add an object)
* Features         : ``scene_features`` (aggregate, human-readable scene descriptors)
* Ground truth     : ``rule_<pattern>`` functions and the ``PATTERNS`` registry
  (sources are documented in RULES.md)

Licence note: the image data (github.com/human-centered-ai-lab/dat-kandinsky-patterns)
has no stated licence. It is downloaded at runtime and must not be committed or
redistributed until the Human-Centered AI Lab has been asked.
"""
from __future__ import annotations

import functools
import itertools
import math
import os
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import cv2
import numpy as np
import pandas as pd
from PIL import Image

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATASET_REPO_URL = "https://github.com/human-centered-ai-lab/dat-kandinsky-patterns.git"
# Commit the session material was validated against (2019-06-03, latest at time of writing).
DATASET_COMMIT = "74b38fc3fa65fa3f39453254905dd3c73192a6c2"

COLORS: dict[str, tuple[int, int, int]] = {
    "red": (255, 0, 0),
    "yellow": (255, 255, 0),
    "blue": (0, 0, 255),
}
SHAPES: tuple[str, ...] = ("circle", "square", "triangle")

# Segmentation thresholds (HSV, OpenCV scale: H in [0, 180), S in [0, 255]).
# A pixel counts as foreground when its saturation exceeds ~35 %; this keeps
# antialiased edge pixels with more than about one third object coverage.
SATURATION_THRESHOLD = 90
NOISE_AREA = 3          # components smaller than this (pixels) are discarded as specks
TINY_AREA = 20          # below this (pixels), shape classification is unreliable -> flagged
# Template residual gap below which the shape call is flagged. Calibrated on randomkf (whose
# captions list every object) and challenge-nr-1: observed gaps are >= 0.055.
AMBIGUOUS_MARGIN = 0.03


def module_dir() -> Path:
    return Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------

def default_data_dir() -> Path:
    """Where the dataset is cloned: $KANDINSKY_DATA_DIR, else ``data/`` next to this file."""
    env = os.environ.get("KANDINSKY_DATA_DIR")
    if env:
        return Path(env).expanduser()
    return module_dir() / "data"


def ensure_dataset(data_dir: Path | str | None = None, verbose: bool = True) -> Path:
    """Clone the Kandinsky dataset repository if needed and return its root.

    Images are fetched at runtime and never redistributed (no licence is stated).
    """
    data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
    repo = data_dir / "dat-kandinsky-patterns"
    if not (repo / "challenge-nr-1").exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        if verbose:
            print(f"Cloning {DATASET_REPO_URL} -> {repo} (about 11k images, 1-2 minutes)")
        subprocess.run(["git", "clone", "--quiet", "--depth", "1", DATASET_REPO_URL, str(repo)], check=True)
    missing = [p.folder for p in PATTERNS.values() if not any((repo / p.folder).rglob("*.png"))]
    if missing:
        raise FileNotFoundError(f"the dataset at {repo} is incomplete: no images in {missing}. Delete the folder "
                                f"and run ensure_dataset() again (or copy the complete repository).")
    if verbose:
        print(f"Kandinsky data: {repo}")
    try:
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
        if head != DATASET_COMMIT and verbose:
            print(f"Note: dataset HEAD {head[:10]} differs from validated commit {DATASET_COMMIT[:10]}.")
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return repo


def load_image(path: Path | str) -> np.ndarray:
    """Load an image as an RGB uint8 array (alpha is dropped; all images are opaque)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")).copy()


def pattern_table(root: Path | str, pattern: str) -> pd.DataFrame:
    """One row per image of a pattern folder: path, source_label, label (1 = true)."""
    folder = Path(root) / PATTERNS[pattern].folder
    rows = []
    for sub in ("true", "false", "counterfactual"):
        for p in sorted((folder / sub).glob("*.png")):
            rows.append({"pattern": pattern, "path": str(p), "file": p.name,
                         "source_label": sub, "label": int(sub == "true")})
    if not rows:  # unlabelled folder such as randomkf
        for p in sorted(folder.glob("*.png")):
            rows.append({"pattern": pattern, "path": str(p), "file": p.name,
                         "source_label": "unlabeled", "label": -1})
    if not rows:
        raise FileNotFoundError(
            f"no images found for pattern {pattern!r} in {folder}. The dataset at {Path(root)} is missing or "
            f"incomplete: delete it and run kt.ensure_dataset() again, or copy the whole "
            f"'dat-kandinsky-patterns' folder (all 7 pattern folders) and set KANDINSKY_DATA_DIR to its parent.")
    return pd.DataFrame(rows)


def read_randomkf_captions(root: Path | str) -> dict[int, list[tuple[str, str]]]:
    """Per-image (colour, shape) list from randomkf/color_shape_size.cap (the generator's own record)."""
    out: dict[int, list[tuple[str, str]]] = {}
    text = (Path(root) / "randomkf" / "color_shape_size.cap").read_text()
    for line in text.strip().splitlines():
        idx, desc = line.split("\t")
        objs = []
        for part in desc.split(" and "):
            words = part.split()
            objs.append((words[-2], words[-1]))
        out[int(idx)] = objs
    return out


# ---------------------------------------------------------------------------
# Scene parsing
# ---------------------------------------------------------------------------

def background_color(image: np.ndarray) -> np.ndarray:
    """Background colour = median of the one-pixel image border (objects never touch the border)."""
    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    return np.median(border, axis=0).astype(np.float32)


def color_label_map(image: np.ndarray) -> np.ndarray:
    """Per-pixel colour index: 0 background, 1 red, 2 yellow, 3 blue (by hue of saturated pixels)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    h, s = hsv[..., 0].astype(np.int16), hsv[..., 1]
    fg = s > SATURATION_THRESHOLD
    lab = np.zeros(image.shape[:2], np.uint8)
    lab[fg & ((h < 15) | (h >= 165))] = 1
    lab[fg & (h >= 15) & (h < 75)] = 2
    lab[fg & (h >= 75) & (h < 165)] = 3
    return lab


def _pixel_solidity(m: np.ndarray) -> float:
    """Pixel count / pixel count of the filled convex hull (robust for small objects)."""
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return 1.0
    hull = cv2.convexHull(np.concatenate(cnts))
    hm = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(hm, hull, 1)
    return float(m.sum()) / max(float(hm.sum()), 1.0)


def _grow_labels(lab: np.ndarray, allowed: np.ndarray) -> None:
    """Geodesic dilation of seed labels into ``allowed`` pixels (in place)."""
    k = np.ones((3, 3), np.uint8)
    while True:
        grown = cv2.dilate(lab.astype(np.uint16), k)
        new = (lab == 0) & allowed & (grown > 0)
        if not new.any():
            return
        lab[new] = grown[new]


def _split_touching(m: np.ndarray, depth: int = 0) -> list[np.ndarray]:
    """Split a same-colour component into convex pieces when several objects touch.

    Objects in a Kandinsky figure are convex and never overlap, but the generator's overlap test
    uses other size formulas than its renderer, so same-coloured objects can touch and form one
    connected component. A non-convex component is split by a watershed on its distance
    transform; the split is accepted only if every piece is itself (nearly) convex.
    """
    area = int(m.sum())
    h, w = m.shape
    aspect = w / float(h)
    if area < TINY_AREA or depth > 3:
        return [m]
    sol = _pixel_solidity(m)
    if sol >= 0.93 and 0.6 <= aspect <= 1.6:
        return [m]
    if sol >= 0.93:  # convex but elongated: two equal squares side by side form a rectangle
        k = int(round(max(aspect, 1 / aspect)))
        if k < 2 or area / float(w * h) < 0.9:
            return [m]
        cuts = np.linspace(0, w if aspect > 1 else h, k + 1).round().astype(int)
        pieces = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            p = np.zeros_like(m)
            if aspect > 1:
                p[:, a:b] = m[:, a:b]
            else:
                p[a:b] = m[a:b]
            pieces.append(p)
        return pieces
    dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    seeds, level = None, 0.0
    for level in np.arange(0.5, dist.max(), 0.5):
        n, comp = cv2.connectedComponents((dist > level).astype(np.uint8), connectivity=8)
        if n - 1 >= 2:
            seeds = comp.astype(np.int32)
            break
    if seeds is None:
        return [m]
    for lev in np.arange(level - 0.5, 0.0, -0.5):
        _grow_labels(seeds, dist > lev)
    _grow_labels(seeds, m.astype(bool))
    pieces = [(seeds == i).astype(np.uint8) for i in range(1, seeds.max() + 1)]
    pieces = [p for p in pieces if p.sum() >= NOISE_AREA]
    if len(pieces) < 2 or any(p.sum() >= TINY_AREA and _pixel_solidity(p) < 0.85 for p in pieces):
        return [m]
    out = []
    for p in pieces:
        out.extend(_split_touching(p, depth + 1))
    return out


def _coverage_alpha(image: np.ndarray, region: np.ndarray, bg: np.ndarray, color: np.ndarray) -> np.ndarray:
    """Antialiasing coverage in [0, 1]: projection of each pixel onto the background->colour line."""
    d = color - bg
    a = ((image.astype(np.float32) - bg) @ d) / float(d @ d)
    return np.clip(a, 0.0, 1.0) * region


def _template_residuals(alpha: np.ndarray, cx: float, cy: float, area: float) -> dict[str, float]:
    """Normalised L1 distance between an object's coverage and each ideal upright shape of equal
    area and centroid, rendered like the generator (supersampled, area-downsampled)."""
    ss = 8 if area < 400 else 4
    return {s: float(np.abs(alpha - _shape_alpha(s, cx, cy, area, alpha.shape, ss)).sum()) / max(area, 1.0)
            for s in SHAPES}


SCENE_COLUMNS = ["id", "color", "shape", "area", "n_pixels", "cx", "cy", "x0", "y0", "w", "h",
                 "x", "y", "size", "fill", "solidity", "shape_margin", "flag"]


def parse_scene(image: np.ndarray | str | Path) -> pd.DataFrame:
    """Parse a Kandinsky figure into one row per object.

    Columns
    -------
    id            object id (reading order: top-to-bottom, left-to-right)
    color, shape  red/yellow/blue, circle/square/triangle
    area          object area in pixels, from antialiasing coverage (sub-pixel accurate)
    n_pixels      pixels in the segmentation mask
    cx, cy        coverage-weighted centroid (pixels); x, y = centroid / image width
    x0, y0, w, h  bounding box of the mask
    size          sqrt(area) / image width
    fill          mask pixels / bounding-box area (circle ~0.79, square ~1, triangle ~0.5)
    solidity      mask pixels / convex-hull pixels
    shape_margin  template residual of the runner-up shape minus that of the chosen shape
    flag          ``ok``; ``tiny`` (area < TINY_AREA px); ``ambiguous`` (shape_margin < AMBIGUOUS_MARGIN);
                  ``merged?`` (non-convex or elongated even after splitting)

    ``scene.attrs["meta"]`` (a ``SceneMeta``) holds ``labels`` (int32 map, pixel -> object id,
    0 = background), ``background`` (RGB) and ``image_shape``; ``render_edit`` and the mask
    helpers use it.

    Method (no learned model): saturation threshold + hue give a colour map; connected
    components per colour (8-connectivity); touching same-colour objects are split by a
    watershed on the distance transform; the shape is the upright template (circle, square,
    triangle) of equal area and centroid that best matches the object's antialiasing coverage.
    """
    if not isinstance(image, np.ndarray):
        image = load_image(image)
    H, W = image.shape[:2]
    bg = background_color(image)
    cmap = color_label_map(image)
    labels = np.zeros((H, W), np.int32)
    colours: dict[int, str] = {}
    next_id = 1
    for cidx, cname in enumerate(COLORS, start=1):
        mask = (cmap == cidx).astype(np.uint8)
        if not mask.any():
            continue
        n, comp, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] < NOISE_AREA:
                continue
            x0, y0, w, h = (int(stats[k, i]) for i in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                                                        cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
            comp_mask = (comp[y0:y0 + h, x0:x0 + w] == k).astype(np.uint8)
            for piece in _split_touching(comp_mask):
                labels[y0:y0 + h, x0:x0 + w][piece.astype(bool)] = next_id
                colours[next_id] = cname
                next_id += 1

    rows = []
    pad = 4
    for oid, cname in colours.items():
        ys, xs = np.nonzero(labels == oid)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        X0, Y0 = max(x0 - pad, 0), max(y0 - pad, 0)
        X1, Y1 = min(x1 + pad, W), min(y1 + pad, H)
        lab_crop = labels[Y0:Y1, X0:X1]
        m = (lab_crop == oid).astype(np.uint8)
        region = _grow(m.astype(bool), lab_crop, oid, 2)
        alpha = _coverage_alpha(image[Y0:Y1, X0:X1], region, bg, np.array(COLORS[cname], np.float32))
        area = float(alpha.sum())
        gy, gx = np.mgrid[Y0:Y1, X0:X1]
        cx, cy = float((alpha * gx).sum() / area), float((alpha * gy).sum() / area)
        res = _template_residuals(alpha, cx - X0, cy - Y0, area)
        ranked = sorted(res, key=res.get)
        shape, margin = ranked[0], res[ranked[1]] - res[ranked[0]]
        w, h = int(x1 - x0), int(y1 - y0)
        n_pix = int(m.sum())
        solidity = _pixel_solidity(m)
        aspect = w / float(h)
        if area >= TINY_AREA and (solidity < 0.85 or not 0.6 <= aspect <= 1.6):
            flag = "merged?"
        elif area < TINY_AREA:
            flag = "tiny"
        elif margin < AMBIGUOUS_MARGIN:
            flag = "ambiguous"
        else:
            flag = "ok"
        rows.append({
            "id": oid, "color": cname, "shape": shape, "area": round(area, 1), "n_pixels": n_pix,
            "cx": cx, "cy": cy, "x0": int(x0), "y0": int(y0), "w": w, "h": h,
            "x": cx / W, "y": cy / W, "size": math.sqrt(area) / W,
            "fill": round(n_pix / float(w * h), 4), "solidity": round(solidity, 4),
            "shape_margin": round(margin, 4), "flag": flag,
        })
    scene = pd.DataFrame(rows, columns=SCENE_COLUMNS)
    if len(scene):
        # stable, reading-order ids (top-to-bottom, left-to-right) make tables easier to discuss
        order = scene.sort_values(["cy", "cx"]).index
        remap = np.zeros(next_id, np.int32)
        for new, old in enumerate(order, start=1):
            remap[scene.at[old, "id"]] = new
        labels = remap[labels]
        scene["id"] = remap[scene["id"].to_numpy()]
        scene = scene.sort_values("id").reset_index(drop=True)
    scene.attrs["meta"] = SceneMeta(labels, bg, (H, W))
    return scene


class SceneMeta:
    """Pixel-level data of a parsed scene, kept in ``scene.attrs['meta']``.

    A plain object (compared by identity) so that ``pd.concat`` of several scenes works;
    the concatenated table simply carries no pixel data.
    """

    def __init__(self, labels: np.ndarray, background: np.ndarray, image_shape: tuple[int, int]):
        self.labels = labels
        self.background = background
        self.image_shape = image_shape

    def __repr__(self) -> str:
        return f"SceneMeta(image_shape={self.image_shape}, objects={int(self.labels.max())})"


def meta(scene: pd.DataFrame) -> SceneMeta:
    m = scene.attrs.get("meta")
    if m is None:
        raise ValueError("this table has no pixel data: pass a scene returned by parse_scene "
                         "(concatenating or rebuilding tables drops it)")
    return m


def object_mask(scene: pd.DataFrame, obj_id: int, grow: int = 0) -> np.ndarray:
    """Boolean mask of one object; ``grow`` dilates it to include faint antialiased edge pixels."""
    mask = meta(scene).labels == obj_id
    if grow:
        mask = _grow(mask, meta(scene).labels, obj_id, grow)
    return mask


def _grow(mask: np.ndarray, labels: np.ndarray, obj_id: int, grow: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    grown = cv2.dilate(mask.astype(np.uint8), k).astype(bool)
    return grown & ((labels == 0) | (labels == obj_id))


def object_masks(scene: pd.DataFrame, grow: int = 2) -> dict[int, np.ndarray]:
    """All object masks (grown to cover the antialiased rim), keyed by object id."""
    return {int(i): object_mask(scene, int(i), grow) for i in scene["id"]}


def background_mask(scene: pd.DataFrame, grow: int = 2) -> np.ndarray:
    """Pixels that belong to no (grown) object."""
    m = np.ones(meta(scene).image_shape, bool)
    for mk in object_masks(scene, grow).values():
        m &= ~mk
    return m


# ---------------------------------------------------------------------------
# Interventions
# ---------------------------------------------------------------------------

def _coverage(image: np.ndarray, region: np.ndarray, bg: np.ndarray, color: np.ndarray) -> np.ndarray:
    """Per-pixel object coverage alpha in [0, 1] inside ``region``, by projecting onto bg->colour."""
    d = color - bg
    a = ((image.astype(np.float32) - bg) @ d) / float(d @ d)
    return np.clip(a, 0.0, 1.0) * region


def _shape_alpha(shape: str, cx: float, cy: float, area: float, hw: tuple[int, int], ss: int = 4) -> np.ndarray:
    """Antialiased coverage map of a shape with a given area and centroid (supersampled like the generator)."""
    H, W = hw
    canvas = np.zeros((H * ss, W * ss), np.uint8)
    X, Y = cx * ss, cy * ss
    if shape == "circle":
        r = math.sqrt(area / math.pi) * ss
        cv2.circle(canvas, (round(X), round(Y)), round(r), 255, -1)
    elif shape == "square":
        half = math.sqrt(area) / 2 * ss
        cv2.rectangle(canvas, (round(X - half), round(Y - half)), (round(X + half), round(Y + half)), 255, -1)
    elif shape == "triangle":
        side = math.sqrt(4 * area / math.sqrt(3)) * ss
        R = side / math.sqrt(3)  # circumradius; centroid == circumcentre for an equilateral triangle
        pts = np.array([(X, Y - R), (X + R * math.cos(math.radians(30)), Y + R / 2),
                        (X - R * math.cos(math.radians(30)), Y + R / 2)])
        cv2.fillConvexPoly(canvas, np.round(pts).astype(np.int32), 255)
    else:
        raise ValueError(f"unknown shape {shape!r}")
    return cv2.resize(canvas, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


@dataclass
class EditError(Exception):
    """Raised when an edit would produce an invalid Kandinsky figure (overlap, out of frame)."""
    message: str

    def __str__(self) -> str:
        return self.message


def render_edit(image: np.ndarray, scene: pd.DataFrame, edit: dict | Sequence[dict],
                allow_overlap: bool = False) -> np.ndarray:
    """Apply one edit (or a list of edits, in order) to a Kandinsky figure and return the new image.

    Edits (``id`` refers to ``scene['id']``):
      {"op": "remove",  "id": 3}
      {"op": "recolor", "id": 3, "color": "blue"}
      {"op": "reshape", "id": 3, "shape": "circle"}       # same centroid and area
      {"op": "resize",  "id": 3, "factor": 0.5}           # area multiplied by factor
      {"op": "move",    "id": 3, "dx": 0.1, "dy": 0.0}    # in fractions of the image width
      {"op": "add", "color": "red", "shape": "triangle", "x": 0.5, "y": 0.5, "area": 900}

    Removal fills the object (and its antialiased rim) with the background colour.
    Recolouring keeps each pixel's antialiasing coverage. Redrawn shapes are supersampled
    4x like the original generator. ``EditError`` is raised when a new or changed object
    would overlap another object or leave the frame, unless ``allow_overlap`` is True.
    Note: the scene is not updated; call ``parse_scene`` on the result if you need it.
    """
    edits = [edit] if isinstance(edit, dict) else list(edit)
    out = image.astype(np.float32).copy()
    bg = meta(scene).background.astype(np.float32)
    labels = meta(scene).labels
    H, W = meta(scene).image_shape
    occupied = labels > 0
    by_id = scene.set_index("id")

    def erase(obj_id: int) -> None:
        nonlocal occupied
        region = object_mask(scene, obj_id, grow=2)
        out[region] = bg
        occupied = occupied & ~region

    def draw(shape: str, color: str, cx: float, cy: float, area: float) -> None:
        nonlocal occupied
        # render only in a window around the shape (the circumradius bounds all three shapes)
        r = math.sqrt(4 * area / math.sqrt(3)) / math.sqrt(3) + 4
        x0, y0 = max(int(cx - r), 0), max(int(cy - r), 0)
        x1, y1 = min(int(cx + r) + 2, W), min(int(cy + r) + 2, H)
        alpha = np.zeros((H, W), np.float32)
        if x1 > x0 and y1 > y0:
            alpha[y0:y1, x0:x1] = _shape_alpha(shape, cx - x0, cy - y0, area, (y1 - y0, x1 - x0))
        if not (x0 > 0 and y0 > 0 and x1 < W and y1 < H) and not allow_overlap:
            raise EditError("edited object leaves the frame")
        footprint = alpha > 0.02
        if not allow_overlap:
            ys, xs = np.nonzero(footprint)
            if len(xs) == 0 or xs.min() < 1 or ys.min() < 1 or xs.max() > W - 2 or ys.max() > H - 2:
                raise EditError("edited object leaves the frame")
            guard = cv2.dilate(footprint.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            if (guard & occupied).any():
                raise EditError("edited object would touch or overlap another object")
        col = np.array(COLORS[color], np.float32)
        out[:] = out * (1 - alpha[..., None]) + col * alpha[..., None]
        occupied = occupied | footprint

    for e in edits:
        op = e["op"]
        if op == "add":
            draw(e["shape"], e["color"], e["x"] * W, e["y"] * W, float(e["area"]))
            continue
        obj = by_id.loc[e["id"]]
        if op == "remove":
            erase(int(e["id"]))
        elif op == "recolor":
            region = object_mask(scene, int(e["id"]), grow=2)
            old = np.array(COLORS[obj["color"]], np.float32)
            a = _coverage(image, region, bg, old)
            new = np.array(COLORS[e["color"]], np.float32)
            out[region] = (bg + a[..., None] * (new - bg))[region]
        elif op in ("reshape", "resize", "move"):
            shape = e.get("shape", obj["shape"]) if op == "reshape" else obj["shape"]
            area = float(obj["area"]) * (e.get("factor", 1.0) if op == "resize" else 1.0)
            cx = obj["cx"] + (e.get("dx", 0.0) * W if op == "move" else 0.0)
            cy = obj["cy"] + (e.get("dy", 0.0) * W if op == "move" else 0.0)
            erase(int(e["id"]))
            draw(shape, obj["color"], cx, cy, area)
        else:
            raise ValueError(f"unknown edit op {op!r}")
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Aggregate features
# ---------------------------------------------------------------------------

def scene_features(scene: pd.DataFrame) -> pd.Series:
    """Human-readable aggregate features of one scene (counts, sameness, sizes, layout)."""
    f: dict[str, float] = {}
    n = len(scene)
    f["n_objects"] = n
    cc = Counter(scene["color"])
    sc = Counter(scene["shape"])
    csc = Counter(zip(scene["color"], scene["shape"]))
    for c in COLORS:
        f[f"n_{c}"] = cc.get(c, 0)
    for s in SHAPES:
        f[f"n_{s}"] = sc.get(s, 0)
    for c in COLORS:
        for s in SHAPES:
            f[f"n_{c}_{s}"] = csc.get((c, s), 0)
    f["n_distinct_colors"] = len(cc)
    f["n_distinct_shapes"] = len(sc)
    f["n_distinct_color_shapes"] = len(csc)
    f["all_same_color"] = int(n > 0 and len(cc) == 1)
    f["all_same_shape"] = int(n > 0 and len(sc) == 1)
    f["has_pair_same_color"] = int(any(v >= 2 for v in cc.values()))
    f["has_pair_same_shape"] = int(any(v >= 2 for v in sc.values()))
    f["has_pair_same_color_and_shape"] = int(any(v >= 2 for v in csc.values()))
    f["n_shapes_exactly_two"] = sum(v == 2 for v in sc.values())
    f["n_colors_exactly_two"] = sum(v == 2 for v in cc.values())
    sizes = scene["size"].to_numpy() if n else np.array([0.0])
    f["mean_size"] = float(sizes.mean())
    f["max_size"] = float(sizes.max())
    f["min_size"] = float(sizes.min())
    f["size_ratio_max_min"] = float(sizes.max() / max(sizes.min(), 1e-6))
    f["total_area_frac"] = float(scene["area"].sum()) / float(np.prod(meta(scene).image_shape)) if "meta" in scene.attrs else float("nan")
    if n >= 2:
        pts = scene[["x", "y"]].to_numpy()
        d = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))[np.triu_indices(n, 1)]
        f["mean_pair_distance"] = float(d.mean())
        f["min_pair_distance"] = float(d.min())
    else:
        f["mean_pair_distance"] = f["min_pair_distance"] = 0.0
    f["n_flagged"] = int((scene["flag"] != "ok").sum()) if n else 0
    return pd.Series(f)


# ---------------------------------------------------------------------------
# Ground-truth rules (see RULES.md for sources and agreement with the labels)
# ---------------------------------------------------------------------------

def rule_onered(scene: pd.DataFrame) -> bool:
    """'contain at least a red object' (generator: SimpleObjectAndShape.ContainsRedObjects)."""
    return bool((scene["color"] == "red").any())


def rule_onetriangle(scene: pd.DataFrame) -> bool:
    """'contain at least a triangle object' (generator: SimpleObjectAndShape.ContainsTriangles)."""
    return bool((scene["shape"] == "triangle").any())


def rule_twopairs(scene: pd.DataFrame) -> bool:
    """Generator ground truth ``twoPairsOnlyOneWithSameColor._gt``, reproduced exactly.

    Two shapes occur exactly twice and exactly one of those two pairs is single-coloured;
    OR one shape occurs four times with two or three distinct colours (a generator branch
    that also accepts e.g. red-red-blue-blue, which the paper's sentence would reject).
    """
    ns = Counter(scene["shape"])
    ncs = Counter(zip(scene["shape"], scene["color"]))
    pair_shapes = [s for s in SHAPES if ns.get(s, 0) == 2]
    quad_shapes = [s for s in SHAPES if ns.get(s, 0) == 4]
    valid = False
    if len(pair_shapes) == 2:
        same = sum(1 for s in pair_shapes for c in COLORS if ncs.get((s, c), 0) == 2)
        valid = same == 1
    if quad_shapes:
        s = quad_shapes[0]
        n_cols = sum(1 for c in COLORS if ncs.get((s, c), 0) > 0)
        valid = n_cols in (2, 3)
    return valid


def rule_twopairs_sentence(scene: pd.DataFrame) -> bool:
    """The paper's sentence (arXiv:1906.00657, s2): two disjoint same-shape pairs,
    one pair with equal colours and the other with different colours."""
    objs = list(zip(scene["shape"], scene["color"]))
    idx = range(len(objs))
    for a, b in itertools.combinations(idx, 2):
        if objs[a][0] != objs[b][0]:
            continue
        for c, d in itertools.combinations([i for i in idx if i not in (a, b)], 2):
            if objs[c][0] != objs[d][0]:
                continue
            same1, same2 = objs[a][1] == objs[b][1], objs[c][1] == objs[d][1]
            if same1 != same2:
                return True
    return False


# --- challenge-nr-1: "objects and shapes" ----------------------------------
# Small objects are arranged on two big shapes (two of: circle, square, triangle).
# Generator geometry (app-kandinsky-pattern-generator, kp/ShapeOnShapes.py), in units of the
# image width: each big shape has centre (x, y) in [0.4, 0.6]^2 and a radius that follows from
# the centre; circle: 20 objects, square: 20 objects, triangle: 21 objects.

ALLOWED_ON_BIG_SHAPE: dict[str, tuple[set[str], set[str]]] = {
    # big shape: (allowed small shapes, allowed colours)
    "circle": ({"square", "triangle"}, {"blue", "yellow"}),
    "triangle": ({"circle", "square"}, {"yellow", "red"}),
    "square": ({"circle", "triangle"}, {"blue", "red"}),
}


def big_shape_slots(kind: str, x, y) -> np.ndarray:
    """Positions (fractions of width) of the small objects that form one big shape.

    ``x`` and ``y`` may be scalars (returns S x 2) or arrays of candidate centres (returns C x S x 2).
    """
    x = np.atleast_1d(np.asarray(x, float))[:, None]
    y = np.atleast_1d(np.asarray(y, float))[:, None]
    scalar = x.shape[0] == 1
    if kind == "circle":
        r = 0.3 - np.minimum(abs(0.5 - x), abs(0.5 - y))
        a = np.arange(20)[None] * 2 * math.pi / 20
        out = np.stack([x + r * np.cos(a), y + r * np.sin(a)], -1)
    elif kind == "triangle":
        r = 0.3 - np.minimum(abs(0.5 - x), abs(0.5 - y))
        dx, dy = r * math.cos(math.radians(30)), r * math.sin(math.radians(30))
        n = 7
        apex = np.stack([x, y - r], -1)
        right = np.stack([x + dx, y + dy], -1)
        left = np.stack([x - dx, y + dy], -1)
        t1 = (np.arange(n + 1) / n)[None, :, None]
        t2 = (np.arange(1, n + 1) / n)[None, :, None]
        t3 = (np.arange(1, n) / n)[None, :, None]
        out = np.concatenate([apex + t1 * (right - apex), right + t2 * (left - right),
                              left + t3 * (apex - left)], 1)
    elif kind == "square":
        r = 0.4 - np.minimum(abs(0.5 - x), abs(0.5 - y))
        n = 5
        step = r / n
        x0, x1, y0, y1 = x - r / 2, x + r / 2, y - r / 2, y + r / 2
        i6, i4 = np.arange(n + 1)[None], np.arange(1, n)[None]
        top = np.stack([x0 + i6 * step, np.broadcast_to(y0, (len(x), n + 1))], -1)
        bot = np.stack([x0 + i6 * step, np.broadcast_to(y1, (len(x), n + 1))], -1)
        lef = np.stack([np.broadcast_to(x0, (len(x), n - 1)), y0 + i4 * step], -1)
        rig = np.stack([np.broadcast_to(x1, (len(x), n - 1)), y0 + i4 * step], -1)
        out = np.concatenate([top, bot, lef, rig], 1)
    else:
        raise ValueError(kind)
    return out[0] if scalar else out


def _score_centres(kind: str, centres: np.ndarray, pts: np.ndarray, tol: float):
    """For candidate centres (C, 2): matched-slot counts, summed match distance, slot->object index."""
    slots = big_shape_slots(kind, centres[:, 0], centres[:, 1])                  # C, S, 2
    d = np.sqrt(((slots[:, :, None, :] - pts[None, None]) ** 2).sum(-1))         # C, S, N
    j = d.argmin(2)                                                              # C, S
    dmin = np.take_along_axis(d, j[..., None], 2)[..., 0]
    ok = dmin < tol
    return ok.sum(1), np.where(ok, dmin, 0).sum(1), np.where(ok, j, -1)


def _fit_big_shape(kind: str, pts: np.ndarray, tol: float) -> tuple[int, float, float, np.ndarray]:
    """Grid-search the centre of a big shape; return (#slots matched, x, y, slot->object index or -1).

    Coarse 0.005 grid over the generator's admissible centres, then a 0.0005 refinement around
    the three best coarse candidates. Ties in the match count are broken by total distance.
    """
    g = np.arange(0.4, 0.6001, 0.005)
    coarse = np.array(list(itertools.product(g, g)))
    m, dist, _ = _score_centres(kind, coarse, pts, tol)
    top = np.lexsort((dist, -m))[:3]
    off = np.arange(-0.005, 0.00501, 0.0005)
    fine = np.concatenate([c + np.array(list(itertools.product(off, off))) for c in coarse[top]])
    m, dist, assign = _score_centres(kind, fine, pts, tol)
    k = np.lexsort((dist, -m))[0]
    return int(m[k]), float(fine[k, 0]), float(fine[k, 1]), assign[k]


@functools.lru_cache(maxsize=8192)
def _fits_cached(key: bytes, n: int, tol: float) -> dict:
    """Big-shape fits keyed by object positions: recolouring or reshaping objects reuses the fit."""
    pts = np.frombuffer(key, dtype=float).reshape(n, 2)
    return {k: _fit_big_shape(k, pts, tol) for k in ("circle", "square", "triangle")}


# Precomputed fits (filled from artifacts/ by kandinsky_model.cached_scenes): the grid search
# takes ~0.3 s per figure, so scoring hundreds of figures live would be slow.
FIT_STORE: dict[tuple, dict] = {}


def fit_key(scene: pd.DataFrame, tol: float = 0.012) -> tuple[bytes, int, float]:
    pts = np.round(scene[["x", "y"]].to_numpy(dtype=float), 6)
    return pts.tobytes(), len(pts), tol


def big_shapes(scene: pd.DataFrame, tol: float = 0.012) -> dict:
    """Recover the two big shapes of a challenge-nr-1 figure from object centroids.

    Each candidate big shape is fitted by grid search over the generator's admissible centres;
    a slot is filled when an object centroid lies within ``tol`` (fraction of width) of it.

    Returns a dict with
      ``kinds``       the two big shapes with the most filled slots;
      ``complete``    every slot of both shapes is filled and every object sits on a slot;
      ``assignment``  object id -> tuple of big-shape kinds it sits on (usually one);
      ``n_shared``    objects that fill a slot in both shapes. This is a generator artefact:
                      when its overlap test fails 1000 times it keeps the layout, and one small
                      object is drawn on top of another, so only one of the two is visible;
      ``fit``         per kind: (filled slots, total slots, centre x, centre y).
    """
    key = fit_key(scene, tol)
    ids = scene["id"].to_numpy()
    fits = FIT_STORE.get(key) or _fits_cached(*key)
    nslots = {k: len(big_shape_slots(k, 0.5, 0.5)) for k in fits}
    _, a, b = max((fits[a][0] + fits[b][0], a, b) for a, b in itertools.combinations(fits, 2))
    assignment: dict[int, tuple[str, ...]] = {}
    for kind in (a, b):
        for j in set(int(v) for v in fits[kind][3] if v >= 0):
            assignment[int(ids[j])] = assignment.get(int(ids[j]), ()) + (kind,)
    n_shared = sum(len(v) == 2 for v in assignment.values())
    complete = (fits[a][0] == nslots[a] and fits[b][0] == nslots[b]
                and len(assignment) == len(scene) and n_shared <= 2)
    return {"kinds": (a, b), "complete": complete, "assignment": assignment, "n_shared": n_shared,
            "fit": {k: (fits[k][0], nslots[k], round(fits[k][1], 4), round(fits[k][2], 4)) for k in fits}}


def rule_challenge1(scene: pd.DataFrame) -> bool:
    """'Small objects are arranged on big shapes; in a big shape of type X no small object of type X
    exists; big squares contain only blue and red objects, big triangles only yellow and red,
    big circles only yellow and blue' (arXiv:1906.00657 s5.1; HCAI challenge page; generator).

    An object hidden under another (see ``big_shapes``) cannot be checked; the visible object
    must satisfy the constraint of at least one of the big shapes it sits on.
    """
    bs = big_shapes(scene)
    if not bs["complete"]:
        return False
    obj = scene.set_index("id")
    for oid, kinds in bs["assignment"].items():
        if not any(obj.at[oid, "shape"] in ALLOWED_ON_BIG_SHAPE[k][0]
                   and obj.at[oid, "color"] in ALLOWED_ON_BIG_SHAPE[k][1] for k in kinds):
            return False
    return True


def challenge1_rule_parts(scene: pd.DataFrame) -> dict[str, bool]:
    """The challenge-nr-1 rule split into its parts, to ask which parts the labels actually test.

    structure   two complete big shapes explain every object
    colours_ok  every object has a colour allowed on its big shape
    shapes_ok   every object has a shape allowed on its big shape (no small X on a big X)
    rule        structure and, per object, colour and shape allowed on the same big shape
    """
    bs = big_shapes(scene)
    obj = scene.set_index("id")
    def ok(part: int) -> bool:
        return all(any((obj.at[i, "shape"] if part == 0 else obj.at[i, "color"]) in ALLOWED_ON_BIG_SHAPE[k][part]
                       for k in ks) for i, ks in bs["assignment"].items())
    structure = bool(bs["complete"])
    return {"structure": structure,
            "colours_ok": structure and ok(1),
            "shapes_ok": structure and ok(0),
            "rule": rule_challenge1(scene)}


def challenge1_object_status(scene: pd.DataFrame) -> pd.DataFrame:
    """Per object of a challenge-nr-1 figure: the big shape(s) it sits on and whether its colour and
    its shape are allowed there. Objects on no recovered big shape get NaN."""
    bs = big_shapes(scene)
    rows = []
    for r in scene.itertuples():
        ks = bs["assignment"].get(int(r.id), ())
        rows.append({"id": int(r.id), "big_shape": "/".join(ks) or None,
                     "colour_ok": any(r.color in ALLOWED_ON_BIG_SHAPE[k][1] for k in ks) if ks else np.nan,
                     "shape_ok": any(r.shape in ALLOWED_ON_BIG_SHAPE[k][0] for k in ks) if ks else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Pattern registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Pattern:
    name: str
    folder: str
    rule: Callable[[pd.DataFrame], bool] | None
    description: str
    rule_type: str           # attribute | counting | relational | compositional | none
    expected_count: Callable[[str], set[int]] | None  # source_label -> admissible object counts


PATTERNS: dict[str, Pattern] = {
    "onered": Pattern("onered", "onered", rule_onered,
                      "contains at least one red object", "attribute", lambda s: {4}),
    "onetriangle": Pattern("onetriangle", "onetriangle", rule_onetriangle,
                           "contains at least one triangle", "attribute", lambda s: {4}),
    "twopairs": Pattern("twopairs", "twopairs-with-same-and-different-colors", rule_twopairs,
                        "two pairs of objects with the same shape: one pair same colour, the other different colours",
                        "relational", lambda s: {4}),
    "challenge1": Pattern("challenge1", "challenge-nr-1", rule_challenge1,
                          "small objects form two big shapes; on a big shape of type X there is no small X, "
                          "with fixed colours per big shape", "compositional",
                          lambda s: {60} if s == "false" else {40, 41}),
    "randomkf": Pattern("randomkf", "randomkf", None, "random figures (no rule; captions list every object)",
                        "none", None),
}


# ---------------------------------------------------------------------------
# Derived patterns: new labels for existing images, computed from parser features
# ---------------------------------------------------------------------------
# The 4-object figures of onered, onetriangle and twopairs (2,200 images) are relabelled by a
# rule over the parsed scene. This gives an attribute, a counting and a relational rule on the
# SAME images, so differences between explanation methods are not differences between datasets.
# The parser reproduces these folders' labels at 100% (reports/parser_validation.md), so the
# derived labels are as reliable as the parse.

def rule_two_red(scene: pd.DataFrame) -> bool:
    """Counting rule: exactly two red objects."""
    return int((scene["color"] == "red").sum()) == 2


def rule_identical_pair(scene: pd.DataFrame) -> bool:
    """Relational rule: two objects have the same colour AND the same shape."""
    return bool(scene.duplicated(["color", "shape"]).any())


@dataclass(frozen=True)
class DerivedPattern:
    name: str
    sources: tuple[str, ...]                          # PATTERNS whose images are reused
    rule: Callable[[pd.DataFrame], bool]             # scene -> label (used for edits)
    label: Callable[[pd.DataFrame], pd.Series]       # feature table -> 0/1 label per image
    train_filter: Callable[[pd.DataFrame], pd.Series]  # feature table -> rows eligible for training
    description: str
    rule_type: str


_FOUR = ("onered", "onetriangle", "twopairs")

DERIVED: dict[str, DerivedPattern] = {
    "has_red": DerivedPattern(
        "has_red", _FOUR, rule_onered, lambda f: (f.n_red > 0).astype(int),
        lambda f: f.n_objects == 4, "contains at least one red object", "attribute"),
    "two_red": DerivedPattern(
        "two_red", _FOUR, rule_two_red, lambda f: (f.n_red == 2).astype(int),
        # negatives with 1 or 3 red objects: 'any red' and 'much red' do not separate the classes
        lambda f: (f.n_objects == 4) & f.n_red.isin([1, 2, 3]),
        "exactly two red objects (trained against figures with one or three)", "counting"),
    "identical_pair": DerivedPattern(
        "identical_pair", _FOUR, rule_identical_pair,
        lambda f: f.has_pair_same_color_and_shape.astype(int), lambda f: f.n_objects == 4,
        "two objects share colour and shape", "relational"),
    # Notebook 05 ("mystery"): the twopairs labels, on a filtered subset. The filter is the
    # answer to the challenge; do not show this entry to participants before the reveal.
    "mystery": DerivedPattern(
        "mystery", ("twopairs",), rule_twopairs, lambda f: f.label.astype(int),
        lambda f: (f.n_objects == 4) & (((f.label == 1) & (f.n_blue >= 2)) | ((f.label == 0) & (f.n_blue <= 1))),
        "twopairs labels on a filtered subset (see 05_challenge.ipynb)", "confounded"),
}


def rule_of(pattern: str) -> Callable[[pd.DataFrame], bool]:
    """Ground-truth rule of a pattern (folder pattern or derived pattern)."""
    if pattern in DERIVED:
        return DERIVED[pattern].rule
    return PATTERNS[pattern].rule
