# Ground-truth rules of the Kandinsky pattern folders

The data repository (`github.com/human-centered-ai-lab/dat-kandinsky-patterns`, commit
`74b38fc`, 2019-06-03) ships images only: no folder states its rule. Each rule below was taken
from a written source and then **checked against the labels** with the scene parser
(`kandinsky_tools.parse_scene`) and the rule functions (`kandinsky_tools.rule_<pattern>`).
A correct rule should be true on (almost) every `true` image and on (almost) no `false` or
`counterfactual` image.

Reproduce: `uv run python validate_parser.py` (writes `reports/parser_validation.md`).

## Summary

| Folder | Rule (natural language) | Code | Rule type | Source | Agreement with labels |
|---|---|---|---|---|---|
| `onered` | The figure contains at least one red object. | `rule_onered` | attribute | Lab booklet (p. 5); generator `ContainsRedObjects` | **100%** (100/100) |
| `onetriangle` | The figure contains at least one triangle. | `rule_onetriangle` | attribute | Generator `ContainsTriangles` | **100%** (100/100) |
| `twopairs-with-same-and-different-colors` | Two pairs of objects with the same shape: in one pair the colours are equal, in the other they differ. | `rule_twopairs` (generator code); `rule_twopairs_sentence` (paper) | relational | arXiv:1906.00657 §2 (Fig. 2); generator `twoPairsOnlyOneWithSameColor._gt` | code: **100%** (2000/2000); paper sentence: 96.4% (see below) |
| `challenge-nr-1` | Small objects form two big shapes. On a big shape of type X there is no small object of type X. Big squares contain only blue and red objects, big triangles only yellow and red, big circles only yellow and blue. | `rule_challenge1` (uses `big_shapes`) | compositional (structure + relational attribute constraints) | arXiv:1906.00657 §5.1 ("Challenge 1 – Objects and Shapes"); HCAI challenge page; generator `ShapeOnShape` | **99.97%** (2999/3000; 1 parser error) |
| `randomkf` | No rule: random figures. | none | none | Generator `RandomKandinskyFigure`; captions `color_shape_size.cap` | not applicable (used to validate the parser: 50/50 images match the captions exactly) |

No rule is unconfirmed among the folders this session uses. `challenge-nr-2` ("nine circles")
and `challenge-nr-3` ("blue and yellow circles") are **not used**: the paper and the challenge
page describe their setup but do not state the rule in words.

## Sources

* **Paper**: H. Müller, A. Holzinger, *Kandinsky Patterns*, arXiv:1906.00657 (v1, 2019).
  §2 states the two-pairs rule as the running example: "the Kandinsky Figure has two pairs of
  objects with the same shape, in one pair the objects have the same colors in the other pair
  different colors, two pairs are always disjunct". §5.1 states the challenge-1 rule (quoted in
  the table). The journal version (Artificial Intelligence, 2021, doi:10.1016/j.artint.2021.103546)
  was not checked.
* **Challenge page**: <https://human-centered.ai/kandinksy-challenge/> (sic) repeats the challenge-1
  rule: "with the restriction that in a big shape of type x, no small object of type x exists".
* **Generator**: `github.com/human-centered-ai-lab/app-kandinsky-pattern-generator` (GPL-3.0),
  `src/kp/SimpleObjectAndShape.py` (`ContainsRedObjects`: "contain at least a red object";
  `ContainsTriangles`: "contain at least a triangle object"; `twoPairsOnlyOneWithSameColor._gt`)
  and `src/kp/ShapeOnShapes.py` (`ShapeOnShape`: "shapes are on shapes but never on the same").
  `src/kpgen.py` shows the calls that produced `onered`, `onetriangle`, `twopairs` and the
  shapes-on-shapes set (1000 images, with counterfactuals).
* **Lab booklet**: `HCAI-Kandinsky-Patterns-for-Humans-online.pdf`, p. 5: "IT CONTAINS AT LEAST ONE
  RED OBJECT". The other booklet patterns are left unsolved for the reader.

## Notes per pattern

### onered, onetriangle
The images are 200 × 200 px with a light-grey (220) background, whereas the current generator
draws 600 px figures on grey 150. So they come from an earlier generator version; the rule,
the 4 objects per figure and the 100% label agreement are consistent with it all the same.
The 100% agreement settles the rule. Only 50 + 50 images exist per folder.

### twopairs: code and sentence disagree on 72 images
The generator's ground-truth function has a second branch: four objects of the **same shape**
with **two or three** colours count as true. With a 2 + 2 colour split (e.g. red, red, blue,
blue squares) no pairing gives one equal-coloured and one mixed pair, so the paper's sentence
says *false*, but the generator (and hence the label) says *true*. All 72 disagreements are
exactly this case. The labels follow the code. This is a good discussion point for the session:
*the ground truth is a program, and a sentence about it is already a hypothesis.*

### challenge-nr-1: structure is recovered geometrically
`big_shapes` fits the generator's three big-shape templates (circle: 20 slots, square: 20,
triangle: 21; centre in [0.4, 0.6]², radius determined by the centre) to the object centroids
by grid search. A figure satisfies the rule when two big shapes explain every object and every
object obeys the shape and colour constraints of its big shape.

* One true image (`true/000931.png`) shows 39 objects although its two big shapes have 40 slots.
  When the generator fails to place the objects without overlap 1000 times, it keeps the
  overlapping layout, so one small object is drawn over another. `big_shapes` reports this as
  one object filling a slot in each shape (`n_shared`), and the rule accepts the visible object
  if it satisfies the constraint of either shape.
* One true image (`true/000512.png`) fails the rule because the parser reads one small yellow
  square (≈ 13 px wide) as a circle. This is the single disagreement (99.97%).

## Shortcuts in the data (what the labels do *not* test)

These follow from the generator code and are confirmed on the parsed images
(`reports/parser_validation.csv`):

| Pattern | Shortcut | Evidence |
|---|---|---|
| challenge-nr-1 | `false` figures are random scatters of **60** objects; `true` and `counterfactual` have 40 or 41 on two big shapes. Count, object size or "objects lie on lines" alone separate `false` from `true`. | mean objects: true 40.7, counterfactual 40.6, false 60.0; mean object size 0.019 vs 0.025 |
| challenge-nr-1 | Counterfactuals keep the layout but draw colour **and** shape at random. Colour alone already separates them: a random figure passes the colour constraints with probability (2/3)^40 ≈ 10⁻⁷. **The shape half of the rule is never needed to fit the labels.** | see `02_model.ipynb`, "Which parts of the rule do the labels test?" |
| onetriangle | `false` figures were made by replacing every triangle with a circle of **half** the size, so circles are over-represented and smaller. | mean circles per figure: false 2.58, true 1.16 |
| onered | `false` figures were made by recolouring red objects **blue**, so blue is over-represented. | mean blue objects per figure: false 2.60, true 1.12 |

## Licence (open issue)

Neither the data repository nor the project page states a licence for the images ("© 2019 by
Holzinger Group. All rights reserved." on the project page). The images are therefore
**downloaded at runtime** (`kandinsky_tools.ensure_dataset`) and never committed or redistributed
(`data/`, `artifacts/` and rendered galleries are git-ignored). The lab should be asked before
images, edited images or models trained on them are shared beyond the session.

## Derived patterns (notebooks 03 and 05)

Notebooks 03 and 05 also use labels that **we** defined: the 2,200 four-object figures of
`onered`, `onetriangle` and `twopairs` are relabelled by a rule over the parsed scene
(`kandinsky_tools.DERIVED`). The parser reproduces these folders' labels at 100%, so the derived
labels are as reliable as the parse. They are *not* Kandinsky Patterns published by the lab.

| Name | Rule | Training data | Rule type | Model test accuracy |
|---|---|---|---|---|
| `has_red` | at least one red object | balanced: 513 with red, 513 without | attribute | 100% |
| `two_red` | exactly two red objects | balanced: 511 with two red, 511 with one or three (so "any red" and "much red" do not separate the classes) | counting | 63.0% |
| `identical_pair` | two objects share colour and shape | balanced: 580 / 580 | relational | 61.5% |
| `mystery` (notebook 05) | the `twopairs` labels, on a subset filtered so that TRUE figures have ≥ 2 blue objects and false figures ≤ 1 | 353 / 353 | confounded on purpose | 97.2% on its own test split; 5.1% (TRUE) and 41.3% (false) on the other twopairs figures |

`mystery` is the answer to the final challenge: do not show this table to participants before the reveal.
