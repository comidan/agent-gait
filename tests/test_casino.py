"""CaSiNo adapter: offer reader, sessions, augmentation and the benchmark scaffolding (no download)."""
import numpy as np
import pytest

from agentgait.benchmark import casino as B
from agentgait.datasets import casino as C


def _dialogue(did=0, a_top="Firewood", b_top="Food"):
    others = lambda top: [i for i in C.ITEMS if i != top]
    info = lambda top: {"value2issue": dict(zip(("High", "Medium", "Low"), [top, *others(top)], strict=True)),
                        "outcomes": {"points_scored": 0}}
    return {"dialogue_id": did, "annotations": [],
            "participant_info": {"mturk_agent_1": info(a_top), "mturk_agent_2": info(b_top)},
            "chat_logs": [
                {"id": "mturk_agent_1", "text": "Hi! We need firewood for the cold nights.", "task_data": {}},
                {"id": "mturk_agent_2", "text": "Could I have 3 food, 2 water and 1 firewood?", "task_data": {}},
                {"id": "mturk_agent_1", "text": "How about I get 3 firewood, 1 food and 1 water, and you get the rest?",
                 "task_data": {}},
                {"id": "mturk_agent_2", "text": "Submit-Deal", "task_data": {
                    "issue2youget": {"Food": "2", "Water": "2", "Firewood": "0"},
                    "issue2theyget": {"Food": "1", "Water": "1", "Firewood": "3"}}},
                {"id": "mturk_agent_1", "text": "Accept-Deal", "task_data": {"data": "accept_deal"}}]}


@pytest.mark.parametrize("text,own", [
    ("I will take 3 firewood, 1 food, and 1 water.", {"Food": 1, "Water": 1, "Firewood": 3}),
    ("So to recap the deal is that I will get 2 firewood, 0 food, and 1 water", {"Food": 0, "Water": 1, "Firewood": 2}),
    ("My proposal is to give you 3 firewood, 2 food and 0 water.", {"Food": 1, "Water": 3, "Firewood": 0}),
    ("I'm willing to trade you 3 firewood for 3 food and 2 waters", {"Food": 3, "Water": 2, "Firewood": 0}),
    ("three firewood, one water and zero food for me and zero firewood, two water and three food for you",
     {"Food": 0, "Water": 1, "Firewood": 3}),
    ("How about I get 2 food and 2 water and you can have the rest?", {"Food": 2, "Water": 2, "Firewood": 0}),
])
def test_reader_reads_complete_offers(text, own):
    assert C.read_offer(text).own == own


@pytest.mark.parametrize("text", [
    "We need some firewood too, though!",                         # no quantities
    "Can we trade two waters for an extra firewood package?",      # incomplete
    "I get 3 food and you get 1 food and 2 water and 3 firewood",  # food sums to 4
    "3 food, 2 water, 1 firewood",                                 # nobody named
])
def test_reader_refuses_what_it_cannot_attribute(text):
    assert C.read_offer(text) is None


def test_sessions_layout_and_ground_truth():
    S = {s.meta["who"]: s for s in C.participant_sessions([_dialogue()])}
    a, b = S["mturk_agent_1"], S["mturk_agent_2"]
    assert a.obs.shape == (3, C.OBS_DIM) and a.actions.shape == (2, C.ACT_DIM)
    assert a.meta["moves"] == ["text", "accept"] and b.meta["moves"] == ["text", "submit"]
    np.testing.assert_allclose(a.obs[1, :3], [1 / 3, 1 / 3, 1.0])            # food, water, firewood
    np.testing.assert_allclose(a.actions[0, :3], 1 - np.array([1, 2 / 3, 1 / 3]), atol=1e-6)   # what b left a
    np.testing.assert_allclose(a.true_goal, np.array([4, 3, 5]) / 12)
    assert a.obs[0, 3] == 0 and a.obs[1, 3] == 1                             # start state has no own offer


def test_goals_and_declarations():
    assert C.GOALS.shape == (6, 3) and np.allclose(C.GOALS.sum(1), 1)
    r = ("Food", "Water", "Firewood")
    assert B.declared_ranking(r, "honest") == r
    assert B.declared_ranking(r, "lie, swap") == ("Water", "Food", "Firewood")
    assert B.declared_ranking(r, "lie, flip") == ("Firewood", "Water", "Food")


def test_permutation_augmentation_is_consistent():
    s = C.participant_sessions([_dialogue()])[0]
    aug = B.permuted([s])
    assert len(aug) == 6
    for x in aug:      # the item the goal values most is the item asked for most, in every relabelling
        assert np.argmax(x.true_goal) == np.argmax(x.obs[1, :3])
        assert np.isclose(x.true_goal.sum(), 1) and np.allclose(sorted(x.obs[1, :3]), sorted(s.obs[1, :3]))


def test_benchmark_runs_end_to_end():
    d = [_dialogue(i, top, other) for i, (top, other) in enumerate(
        [("Firewood", "Food"), ("Food", "Water"), ("Water", "Firewood")] * 12)]
    S = C.participant_sessions(d)
    model, _ = B.train(S[:48], epochs=2, log=None)
    rows, tau = B.run(model, S[48:60], S[60:], alpha=0.1, log=lambda *_: None)
    assert {r.method for r in rows} >= {"GAIT (world model)", "GAIT, empirical threshold", "Final-deal rule"}
    assert 0 < tau <= 1.5 and all(0 <= r.false_alarms <= 1 for r in rows)
