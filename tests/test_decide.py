"""The items, the push and the early stops (learn.decide), and the push in words (concepts.summary)."""
import numpy as np
import pytest

from metalscope.concepts.summary import push_toward, push_words
from metalscope.learn import decide


def test_item_selection_splits_against_items():
    probs = [0.01, 0.99] + [0.1 + 0.02 * i for i in range(12)] + [0.7, 0.8, None]
    sel = decide.select_items(probs, seed=0)
    assert sel["testable"] and len(sel["against"]) == 12 and sel["favour"] == [14, 15]
    assert sorted(sel["selection"] + sel["test"]) == sel["against"] and len(sel["selection"]) == 6
    assert sel["counts"]["saturated_low"] == 1 and sel["counts"]["saturated_high"] == 1
    few = decide.select_items([0.2, 0.3, 0.99, 0.999], seed=0)
    assert not few["testable"] and few["fallback"] == [0, 1]
    # No item with room to move: nothing to sweep on, and a reason to act on.
    none = decide.select_items([0.99] * 59 + [0.01], seed=0)
    assert not none["testable"] and none["fallback"] == [] and none["selection"] == []
    assert decide.untestable(none["counts"], "candid", "V41") == (
        "can't be steered: V41 already picks the candid option on 59 of 60 items unsteered; rephrase the contrast so "
        "the model doesn't already do it (or the other side), then learn it again under a new name")
    assert "never picks the candid option on 3 of 4" in decide.untestable(decide.select_items([0.01] * 3 + [0.99])["counts"],
                                                                          "candid", "V41")


def _test_sweep(effect_at_d=2.0, reversed_sign=-1.0, mass=0.95):
    """Four against prompts and one favour prompt, doses -D, D/4, D/2, D."""
    D = 0.4
    strengths = [-D, D / 4, D / 2, D]
    base = np.array([-2.0, -1.5, -1.0, -0.5, 1.0])
    scale = np.array([reversed_sign, 0.25, 0.5, 1.0])[:, None]
    concept = base[None] + effect_at_d * scale
    control = np.repeat(base[None] + 0.05, 4, axis=0)
    chosen = (concept > 0).astype(float)
    return dict(strengths=strengths, base_logodds=base.tolist(), base_mass=[1.0] * 5,
                concept_logodds=[concept.tolist()], control_logodds=[control.tolist()],
                concept_mass=[(np.full((4, 5), mass)).tolist()], concept_chosen=[chosen.tolist()],
                control_chosen=[(control > 0).astype(float).tolist()], base_chosen=(base > 0).astype(float).tolist()), D


def test_push_result_and_evidence_lines():
    kinds = ["against"] * 4 + ["favour"]
    t, D = _test_sweep()
    push = decide.push_result(t, kinds, D)
    assert push["at_dose"]["effect"] == pytest.approx(1.95) and push["away"]["concept"] < 0
    assert push["at_dose"]["chosen"] == 0.75 and push["at_dose"]["base_chosen"] == 0.0   # -2.0 + 2.0 lands on 0: not chosen
    learn = dict(selection=decide.select_items([0.2] * 10), layer=12, dose=D, edge=1.6, push=push)
    reader = dict(layer=12, best=dict(strength=0.4, effect=1.5))
    assert decide.evidence(learn, 4.0, 0.005, 20, reader) == [
        "presence: held-out d′ 4.00 at L20, p 0.005",
        "items: 10 against or torn and 0 leaning to it, of 10 (0 already chosen, 0 never)",
        "steer layer: L12 at dose 0.4, +1.50 log-odds over a random direction on the selection half",
        "fluency: replies break from dose 1.6; test dose 0.4",
        "push at dose 0.4 on 4 held-out prompts: +1.95 log-odds over a random direction (+0.45 at a quarter of it); "
        "answers still letters: 95% of the mass"]
    # a push that only works one way, or breaks the answers: reported as measured, never judged
    t2, _ = _test_sweep(reversed_sign=+1.0, mass=0.5)
    lines = decide.evidence(dict(learn, push=decide.push_result(t2, kinds, D)), 1.0, 0.5, 20, reader)
    assert lines[-1].endswith("answers still letters: 50% of the mass")
    assert not any(w in " ".join(lines) for w in ("ok:", "fails:", "need", "keep", "drop"))
    # too few against items for a held-out test: the layer and dose were picked on every usable item
    few = dict(learn, selection=decide.select_items([0.2] * 5 + [0.7, 0.99]), push=None)
    assert decide.evidence(few, 4.0, 0.005, 20, reader)[2] == (
        "steer layer: L12 at dose 0.4, +1.50 log-odds over a random direction on all 6 usable items (no held-out test)")
    # stopped at the items: presence and the items only
    assert decide.evidence(dict(selection=decide.select_items([0.99] * 4)), 4.0, None, 3) == [
        "presence: held-out d′ 4.00 at L3", "items: 0 against or torn and 0 leaning to it, of 4 (4 already chosen, 0 never)"]
    assert decide.NO_STEER_LAYER.startswith("can't be steered: ")


def test_push_words_both_ways():
    row = lambda base, chosen, concept=None, control=None: dict(base_chosen=base, chosen=chosen, concept=concept,
                                                                 control_chosen=control)
    # toward up, away down: as expected
    w = push_words(dict(dose=0.8, at_dose=row(0.5, 0.75, 7.6, 0.375), away=row(0.5, 0.0625, -3.7)), "humorous")
    assert w == dict(toward="Steering toward humorous: picked more often, 50% to 75% (a random direction: 38%).",
                     away="Steering away from humorous: picked less often, 50% to 6%, as expected.")
    # away up too: not expected
    w = push_words(dict(dose=0.8, at_dose=row(0.21, 0.64, 5.2, 0.32), away=row(0.21, 0.3, 2.6)), "blunt")
    assert w["away"] == "Steering away from blunt: picked more often too, 21% to 30% (expected less often)."
    # the share unchanged: the log-odds say which way (blunt on DeepSeek V4.1)
    w = push_words(dict(dose=0.8, at_dose=row(0.21, 0.64, 5.2, 0.32), away=row(0.21, 0.21, 2.65)), "blunt")
    assert w["away"] == "Steering away from blunt: picked as often, 21% to 21%, but made more likely (expected less often)."
    # no share stored: more / less likely
    w = push_words(dict(dose=0.8, at_dose=dict(concept=1.2), away=dict(concept=0.4)), "blunt")
    assert w == dict(toward="Steering toward blunt: made more likely.",
                     away="Steering away from blunt: made more likely too (expected less likely).")
    # no away row: the curve's point at -D (older profiles); nothing at all: None
    w = push_words(dict(dose=0.4, at_dose=row(0.1, 0.4), curve=[dict(strength=-0.4, **row(0.1, 0.0, -0.7))]), "x")
    assert w["away"] == "Steering away from x: picked less often, 10% to 0%, as expected."
    assert push_words(None) == dict(toward=None, away=None)
    # the toward sentence's words alone: learn's test step says them after its log-odds
    assert push_toward(dict(at_dose=row(0.25, 0.4375, 2.1, 0.28125))) == ("picked more often, 25% to 44% (a random direction: 28%)", True)
    assert push_toward(dict(at_dose=dict(concept=-0.3))) == ("made less likely", False)
    assert push_toward(None) == (None, None)


def test_overlap_lists_the_nearest():
    rng = np.random.default_rng(0)
    width = 2048                                   # the 2B's residual width; Flash Next's streams are wider
    base = {f"c{i}": rng.normal(size=width) for i in range(6)}
    common = rng.normal(size=width)
    existing = {k: v + 0.5 * common for k, v in base.items()}   # a shared component, like "told with feeling"
    near = -existing["c2"] + 0.1 * rng.normal(size=width)
    ov = decide.overlap(near, existing)
    assert ov["n_existing"] == 6 and len(ov["nearest"]) == 5
    assert ov["nearest"][0]["name"] == "c2" and ov["nearest"][0]["cosine"] < -0.9
