"""Plotting helpers for the session notebooks (kept out of notebook cells)."""
from __future__ import annotations

import json
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import kandinsky_tools as kt


def show_images(images: Sequence[np.ndarray], titles: Sequence[str] | None = None, cols: int = 6,
                size: float = 2.4, suptitle: str | None = None) -> None:
    n = len(images)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, size * rows + (0.4 if suptitle else 0)),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (ax, img) in enumerate(zip(axes.ravel(), images)):
        ax.imshow(img)
        if titles is not None:
            ax.set_title(titles[i], fontsize=8)
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    plt.show()


def show_examples(frame: pd.DataFrame, per_group: int = 4, by: str = "source_label", seed: int = 0) -> None:
    """A row of example images for each group (e.g. true / false / counterfactual)."""
    imgs, titles = [], []
    for g, d in frame.groupby(by, sort=False):
        for r in d.sample(n=min(per_group, len(d)), random_state=seed).itertuples():
            imgs.append(kt.load_image(r.path))
            titles.append(str(g))
    show_images(imgs, titles, cols=per_group)


def show_edits(edits: pd.DataFrame, prob_edit: np.ndarray, prob_base: dict[str, float], n: int = 6,
               effects: Sequence[str] | None = None, seed: int = 0) -> None:
    """Original | edited pairs with the model's P(true) and the rule value before/after."""
    e = edits.assign(p=prob_edit)
    if effects is not None:
        e = e[e.effect.isin(effects)]
    e = e.sample(n=min(n, len(e)), random_state=seed)
    fig, axes = plt.subplots(len(e), 2, figsize=(6, 3 * len(e)), squeeze=False)
    for (a0, a1), r in zip(axes, e.itertuples()):
        edit = json.loads(r.edit)
        a0.imshow(kt.load_image(r.base_path))
        a0.set_title(f"original: rule={bool(r.rule_before)}\nmodel P(true)={prob_base[r.base_path]:.2f}", fontsize=9)
        a1.imshow(r.image)
        what = {k: v for k, v in edit.items() if k != "op"}
        a1.set_title(f"{edit['op']} {what} [{r.effect}]\nrule={bool(r.label)}  model P(true)={r.p:.2f}", fontsize=9)
        for a in (a0, a1):
            a.axis("off")
    fig.tight_layout()
    plt.show()


def plot_learning_curve(log: pd.DataFrame, metrics: dict[str, str], human_n: int = 12) -> None:
    """Accuracy against training-set size per pattern; points = seeds, line = mean."""
    pats = list(dict.fromkeys(log["pattern"]))
    fig, axes = plt.subplots(1, len(pats), figsize=(4.2 * len(pats), 3.6), squeeze=False, sharey=True)
    for ax, pat in zip(axes[0], pats):
        d = log[(log.pattern == pat) & (log.augmentation == "rule_safe")]
        for col, label in metrics.items():
            if col not in d or d[col].isna().all():
                continue
            g = d.groupby("n_train")[col]
            ax.plot(g.mean().index, g.mean().values, marker="o", label=label)
            ax.scatter(d["n_train"], d[col], s=10, alpha=0.4)
        ax.axvline(human_n, ls=":", c="grey")
        ax.text(human_n * 1.05, 0.03, "humans: ~12 examples", fontsize=8, color="grey")
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.axhline(0.5, ls="--", c="lightgrey", lw=0.8)
        ax.set_title(pat)
        ax.set_xlabel("training images (log scale)")
    axes[0][0].set_ylabel("accuracy")
    axes[0][-1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    plt.show()


def show_fewshot(frame: pd.DataFrame, n: int = 8, seed: int = 0, cols: int | None = None) -> pd.DataFrame:
    """n labelled examples (half true, half false), shuffled. Returns the rows shown, so that
    they can be left out when the hypotheses are scored."""
    k = n // 2
    shown = pd.concat([frame[frame.label == 1].sample(n=k, random_state=seed),
                       frame[frame.label == 0].sample(n=n - k, random_state=seed)]).sample(frac=1.0, random_state=seed)
    titles = [f"#{i + 1}  {'TRUE' if r.label == 1 else 'false'}" for i, r in enumerate(shown.itertuples())]
    show_images([kt.load_image(p) for p in shown.path], titles, cols=cols or min(n, 6), size=2.3)
    return shown


def show_failures(fails: pd.DataFrame, n: int = 6, seed: int = 0) -> None:
    """Images where a hypothesis disagrees with the label (columns path, label, predicted)."""
    if fails.empty:
        print("No failures on these images.")
        return
    f = fails.sample(n=min(n, len(fails)), random_state=seed)
    titles = [f"label {'TRUE' if r.label == 1 else 'false'} | yours {'TRUE' if r.predicted == 1 else 'false'}"
              for r in f.itertuples()]
    show_images([kt.load_image(p) for p in f.path], titles, cols=min(len(f), 6), size=2.3)
