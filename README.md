# Do XAI explanations reflect the reasoning humans use? Kandinsky Patterns

Half-day session, 13:00–17:00. Participants first infer hidden rules from a few examples, then
test whether a trained model, and the explanations of that model, recover the rule. Kandinsky
Patterns (Müller & Holzinger, arXiv:1906.00657) come with a known ground-truth rule, so for once
we can **measure** whether an explanation is right instead of judging whether it looks plausible.

Thesis of the session: pixel attribution shows *where* a model looks, not *what rule* it applies.

## Notebooks and schedule

| Slot | Notebook | Content | Run time (CPU, full / `FAST=1`) |
|---|---|---|---|
| 13:15–14:15 How humans solve it | `01_human_reasoning.ipynb` | 6–12 labelled examples per pattern (onered → onetriangle → twopairs → challenge-1); groups write hypotheses as predicates over the scene table; scoring on 400 unseen figures with failure galleries; the facilitators' examples (right and plausible-but-wrong); rule reveal; humans vs model at N = 12 | 12 s / 11 s |
| 14:30–15:30 How the model solves it | `02_model.ipynb` | What the labels test, augmentation audit, accuracy by negative type, minimal-edit test set, violation dose–response, learning curves | 3 min 8 s / 39 s |
| 14:30–15:30 (end) and 15:45 (start) | `03_pixel_xai_evaluated.ipynb` | §1–2 (end of the 14:30 slot): Grad-CAM, DeepLIFT, LIME, SHAP; sanity check by model randomisation. §3–7 (15:45 slot): relevance mass, deletion curves, rule-flipping edits, exact object Shapley values and interactions, object-level LIME on challenge-1; attribute vs counting vs relational rule | 2 min 48 s / 48 s |
| 15:45–17:00 Human reasoning vs model explanations | `04_from_pixels_to_rules.ipynb` | Your hypotheses tested against the model with contrast figures; surrogate decision tree and Anchors-style rules fitted to the model's predictions (fidelity, coverage); disagreement mining; linear probe (decodable ≠ used); optional Popper export | 36 s / 22 s |
| 15:45–17:00 Final challenge (last ~35 min) | `05_challenge.ipynb` | A model with a hidden shortcut; groups find out what it learned with the tools of 03–04; hidden answer cell (`REVEAL = True`) | 26 s / 11 s |

Run log of the last headless runs (all notebooks, both modes, no errors): `reports/notebook_runs.log`.
`Kandinsky_XAI_Challenge-1.ipynb` is the colleague's original notebook. It is left unchanged, and its
training code is reused in `kandinsky_model.py`.

## Files

| File | Purpose |
|---|---|
| `kandinsky_tools.py` | Data download, scene parser (`parse_scene`), interventions (`render_edit`), features (`scene_features`), ground-truth rules, derived patterns (`DERIVED`) |
| `kandinsky_model.py` | Training, checkpoints, evaluation, minimal-edit test sets, scene-table caches; CLI `train-all` and `prepare` |
| `kandinsky_xai.py` | Grad-CAM, DeepLIFT, LIME, SHAP, object Shapley values and interactions, object LIME, relevance mass, deletion curves, randomisation sanity check |
| `kandinsky_rules.py` | Contrast figures, hypothesis tests, surrogate trees, empirical Anchors, linear probe, Popper export |
| `kandinsky_hypotheses.py` | Helpers for writing hypotheses (`count`, `has`, `pairs`, `on_big_shape`, ...) and scoring them |
| `hypotheses.py` | **Edited by groups**: the facilitators' example hypotheses plus a template; notebooks 01 and 04 import it |
| `kandinsky_plots.py` | Plot helpers |
| `validate_parser.py` | Runs the parser and the rules on every image; writes `reports/parser_validation.{md,csv}` |
| `RULES.md` | Each pattern's rule, its sources, its agreement with the labels; the derived patterns (contains the challenge answer) |
| `reports/` | Parser validation report, training and notebook run logs; `galleries/` contains images and is git-ignored |
| `checkpoints/` | Trained models (`*.pt`, git-ignored), split lists, `training_log.csv` |
| `artifacts/` | Caches built by `prepare` (scene tables, big-shape fits, edited figures; ~70 MB): git-ignored, contains images |

## Setup

```bash
cd 01
uv sync                     # Python 3.11, CPU-only PyTorch
uv run jupyter lab
```

The image repository (about 360 MB, 11k images) is cloned into `01/data/` on first use. Set
`KANDINSKY_DATA_DIR` to put it elsewhere.

**Google Colab:** copy `01/` (the `.py` files, `hypotheses.py`, `checkpoints/`) to Google Drive,
mount Drive, and `os.chdir` into the folder (see the first cell of each notebook). The notebooks
install any missing packages. Without `artifacts/`, notebooks 04 and 05 build their edited figures
on first use (about 5 minutes for 04).

## Before the session

1. `uv run python kandinsky_model.py train-all`: trains the 36 checkpoints of notebooks 01–02 (4 full models,
   the colleague's augmentation variant and a 20-epoch variant of challenge-1, and learning-curve models for
   N = 12, 50, 200 with 3 seeds). Took **about 1 h 45 min** on a 2025 laptop CPU (Core Ultra 7 265U, no GPU);
   see `reports/train_all.log`. **Keep the laptop from sleeping.** It skips existing checkpoints, so an
   interrupted run can simply be restarted.
2. `uv run python kandinsky_model.py train-all --patterns has_red two_red identical_pair mystery`: the four
   models of notebooks 03 and 05 (about 30 min; `reports/train_derived.log`).
3. `uv run python kandinsky_model.py prepare`: parses every figure once and builds the edited figures for
   notebooks 04 and 05 (about 5 min; `reports/prepare.log`). The run times above assume it has been done.
4. `uv run python validate_parser.py` (optional, about 7 minutes): re-checks the parser and the rules.
5. Smoke-test every notebook: `FAST=1 uv run jupyter nbconvert --to notebook --execute <nb> --output /tmp/x.ipynb`.
6. Check that `hypotheses.py` contains only the facilitators' examples (no group hypotheses from a previous run).
7. Hand participants the folder **with** `checkpoints/*.pt`. Do not hand out `data/` or `artifacts/` (licence).
   The challenge answer is readable in the source (`RULES.md`, `kandinsky_tools.DERIVED["mystery"]`);
   ask participants not to look, or remove the `RULES.md` section from their copy.

## Open issues

* **Licence.** The image repository states no licence, and the project page says "All rights reserved".
  Images are downloaded at runtime and never committed. Ask the Human-Centered AI Lab before sharing
  images, edited images, or models trained on them outside the session.
* **Rules.** All rules used are confirmed (see `RULES.md`). `challenge-nr-2` and `challenge-nr-3` are
  not used, because no source states their rules in words. Notebooks 03 and 05 also use four *derived*
  rules that we defined over the parsed figures (`RULES.md`, "Derived patterns").
* **twopairs:** the paper's sentence and the generator's code disagree on 72 of the 1000 true images.
  The labels follow the code (`RULES.md`). Notebook 01 uses this as a discussion point.
* **Weak counting and relational models.** The `two_red` (63%) and `identical_pair` (61.5%) models of
  notebook 03 are barely above chance. Notebook 03 says so and uses it (explanations of weak models still
  "look right"), but comparing methods on *competent* counting and relational models would need more
  figures (they could be generated with `render_edit`) or longer training.
* **Anchors.** `alibi` is under the Business Source License and was not used. `anchor-exp` (BSD) needs a
  classifier over feature vectors, and our model only takes images, so it would explain a second surrogate.
  `kandinsky_rules.empirical_anchor` runs the same precision/coverage search on real probe figures.
* **Popper (ILP) not run.** SWI-Prolog was not available on the build machine; notebook 04 only writes the
  Popper input files (`artifacts/popper/`), and the export is untested with Popper itself.
* **Object LIME on challenge-1.** The library's sampling (each object hidden with probability ½) gives
  all-zero weights on 40-object figures; notebook 03 shows this and adds a sparse variant written for the
  session (`kandinsky_xai.object_lime_sparse`, removal probability 10%).
* **Previous session folder.** `../02/` contains only a partial virtual environment (no `pyproject.toml`,
  no notebooks), so the style was matched to the description in the task rather than to the files.
