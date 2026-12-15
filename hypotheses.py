"""Hypotheses about the hidden rules, written as Python predicates over the scene table.

GROUPS: add your hypotheses at the end of this file, using the template. Notebook 01 scores them
against the labels; notebook 04 tests them against the trained model (restart the kernel, or
run ``importlib.reload(hypotheses)``, after editing).

The ``example:`` hypotheses below were written by the facilitators. Some are right, some are
plausible but wrong. Do not read them before your group has written its own!
"""
from kandinsky_hypotheses import (all_same, big_shape_kinds, biggest, count, count_pairs, exists_pair,  # noqa: F401
                                  has, hypothesis, n_distinct, objects, on_big_shape, pairs, value_counts)

# ---------------------------------------------------------------------------
# Template (copy, rename, edit)
# ---------------------------------------------------------------------------
#
# @hypothesis("onered", "group A: <your rule in words>")
# def group_a_onered(scene):
#     return has(scene, color="red")
#
# Patterns: "onered", "onetriangle", "twopairs", "challenge1".
# Columns of scene: id, color, shape, size, x, y (and more, see kandinsky_tools.parse_scene).
# Helpers: count, has, n_distinct, all_same, value_counts, pairs, exists_pair, count_pairs,
#          biggest, objects; for challenge1: big_shape_kinds, on_big_shape.


# ---------------------------------------------------------------------------
# Facilitator examples
# ---------------------------------------------------------------------------

@hypothesis("onered", "example: contains a red object")
def ex_onered_red(scene):
    return has(scene, color="red")


@hypothesis("onered", "example: more red than blue")
def ex_onered_more_red(scene):
    return count(scene, color="red") > count(scene, color="blue")


@hypothesis("onered", "example: at most one blue object")
def ex_onered_few_blue(scene):
    return count(scene, color="blue") <= 1


@hypothesis("onetriangle", "example: contains a triangle")
def ex_onetriangle_triangle(scene):
    return has(scene, shape="triangle")


@hypothesis("onetriangle", "example: at most one circle")
def ex_onetriangle_few_circles(scene):
    return count(scene, shape="circle") <= 1


@hypothesis("twopairs", "example: two shapes occur twice each")
def ex_twopairs_two_shape_pairs(scene):
    return sorted(value_counts(scene, "shape").values()) == [2, 2]


@hypothesis("twopairs", "example: paper sentence (two same-shape pairs, one same colour, one not)")
def ex_twopairs_sentence(scene):
    import kandinsky_tools as kt
    return kt.rule_twopairs_sentence(scene)


@hypothesis("twopairs", "example: an identical pair and at most two shapes")
def ex_twopairs_identical(scene):
    return exists_pair(scene, same=["shape", "color"]) and n_distinct(scene, "shape") <= 2


@hypothesis("challenge1", "example: objects form two big shapes")
def ex_c1_structure(scene):
    return len(big_shape_kinds(scene)) == 2


@hypothesis("challenge1", "example: two big shapes, no small X on a big X")
def ex_c1_shapes(scene):
    kinds = big_shape_kinds(scene)
    return len(kinds) == 2 and all(not (on_big_shape(scene, k)["shape"] == k).any() for k in kinds)


@hypothesis("challenge1", "example: two big shapes, allowed colours per big shape")
def ex_c1_colours(scene):
    allowed = {"circle": {"blue", "yellow"}, "triangle": {"yellow", "red"}, "square": {"blue", "red"}}
    kinds = big_shape_kinds(scene)
    return len(kinds) == 2 and all(on_big_shape(scene, k)["color"].isin(allowed[k]).all() for k in kinds)


@hypothesis("challenge1", "example: fewer than 50 objects")
def ex_c1_few_objects(scene):
    return count(scene) < 50


# ---------------------------------------------------------------------------
# Group hypotheses (add below)
# ---------------------------------------------------------------------------
