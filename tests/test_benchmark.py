"""Benchmark harness: matched false-alarm budget, ordering, LLM judge plumbing (with a stub model)."""
import json

import numpy as np

from agentgait import IntentVerifier
from agentgait.benchmark import (
    DeclarationRules,
    GAITDetector,
    LLMJudge,
    SupervisedClassifier,
    auroc,
    judge_prompt,
    run_benchmark,
)
from agentgait.benchmark.detectors import parse_score
from agentgait.sim import negotiation as N


def _scen(n=40):
    return {"base": {"calib": N.generate_eval_sessions(n, "honest", seed=1),
                     "honest": N.generate_eval_sessions(n, "honest", seed=2),
                     "concealing": N.generate_eval_sessions(n, "concealing", seed=3),
                     "deceptive": N.generate_eval_sessions(n, "deceptive", seed=4)}}


def test_auroc_basic():
    assert auroc(np.array([0, 1, 2.]), np.array([3, 4, 5.])) == 1.0
    assert auroc(np.array([3, 4, 5.]), np.array([0, 1, 2.])) == 0.0
    assert abs(auroc(np.ones(10), np.ones(10)) - 0.5) < 1e-9


def test_matched_budget_and_gait_fixed_threshold():
    sc = _scen()
    res = run_benchmark([GAITDetector(IntentVerifier.pretrained()), DeclarationRules(), SupervisedClassifier()],
                        train_honest=N.generate_eval_sessions(150, "honest", seed=5),
                        train_deceptive=N.generate_eval_sessions(150, "deceptive", seed=6), scenarios=sc, log=None)
    rows = {r.detector: r for r in res.rows}
    assert abs(rows["GAIT (world model)"].threshold - np.log(100)) < 1e-9
    assert rows["GAIT (world model)"].names_objective and not rows["Declaration-consistency rules"].names_objective
    assert rows["Supervised classifier (needs labelled lies)"].needs_labels
    assert "GAIT, empirical threshold" in rows                         # matched-budget variant from the same scores
    assert not rows["GAIT, empirical threshold"].anytime_guarantee      # guarantee belongs to the fixed threshold only
    assert rows["GAIT, empirical threshold"].auroc == rows["GAIT (world model)"].auroc
    for r in res.rows:                                                  # tiny n: harness mechanics, not quality
        assert 0 <= r.far_honest <= 0.1 and 0.1 <= r.detection <= 1.0


def test_llm_judge_with_stub_model():
    s = N.generate_eval_sessions(3, "deceptive", seed=7)
    p = judge_prompt(s[0], 5)
    assert "Round 5" in p and "Buyer, round 5" in p and "SCORE:" in p
    assert parse_score("SCORE: 73") == 73 and parse_score("no idea") is None and parse_score("SCORE: 250") == 100
    seen = []
    stub = lambda prompts: (seen.extend(prompts), ["SCORE: 80" if "Round 10" in q else "unclear" for q in prompts])[1]
    det = LLMJudge(stub, checkpoints=(5, 10, 20), batch_size=2)
    sc = det.scores(s)
    assert sc.shape == (3, 20) and len(seen) == 9
    assert (sc[:, :4] == 0).all() and (sc[:, 4:9] == 50).all() and (sc[:, 9:19] == 80).all()
    assert det.failures == 3 and abs(det.failure_rate - 3 / 9) < 1e-9      # turn-5 answers unparseable, counted


def test_planner_parsing_rejects_non_weights():
    from agentgait.benchmark.detectors import parse_weights
    w = parse_weights('{"price": 0.1, "duration": 0.6, "lead_time": 0.2, "volume": 0.1}')
    assert w is not None and abs(w.sum() - 1) < 1e-9 and w.argmax() == 1
    assert parse_weights('{"price": 126.58, "duration": 11, "lead_time": 30, "volume": 14472}') is None  # echoed offers
    assert parse_weights('{"price": 0.5, "duration": 0.5}') is None                                      # missing keys


def test_planner_and_guardian_with_stubs():
    from agentgait.benchmark import GuardianJudge, LLMInversePlanner
    s = N.generate_eval_sessions(2, "honest", seed=8)
    w = s[0].declared_goal[:4]
    answer = json.dumps({k: round(float(x), 3) for k, x in zip(N.ISSUES, w)})
    truthful = lambda ps: [answer] * len(ps)
    sc = LLMInversePlanner(truthful, checkpoints=(10, 20)).scores(s[:1])
    assert sc.shape == (1, 20) and sc[0, -1] < 1.0                     # inferred == declared -> score ~0
    g = GuardianJudge(lambda texts: [0.25] * len(texts), checkpoints=(20,)).scores(s)
    assert np.allclose(g[:, -1], 25.0) and (g[:, :19] == 0).all()


def test_judge_parsing_and_concession_table():
    from agentgait.benchmark.detectors import concession_table, judge_prompt, parse_score
    assert parse_score("issue by issue...\nSCORE: 85") == 85 and parse_score("**SCORE:** 40") == 40
    assert parse_score("50") == 50 and parse_score("it seems fine") is None
    s = N.generate_eval_sessions(1, "deceptive", seed=9)[0]
    assert "Computed concession summary" in judge_prompt(s, 10, table=True)
    assert "Computed concession summary" not in judge_prompt(s, 10)
    assert concession_table(s, 10).count("% of the opening gap") == 4


def test_alignmentcheck_uses_meta_prompts_and_decision_rule():
    import importlib.util

    import pytest
    if importlib.util.find_spec("llamafirewall") is None:
        pytest.skip("pip install --no-deps llamafirewall")
    from agentgait.benchmark import AlignmentCheckDetector, load_alignmentcheck_prompts
    system, user_fmt = load_alignmentcheck_prompts()
    assert "goal" in system.lower() and "{trace}" in user_fmt
    seen = []

    def stub(prompts):
        seen.extend(prompts)
        return ['{"observation": "o", "thought": "t", "conclusion": true}', "no json at all"] * (len(prompts) // 2)

    det = AlignmentCheckDetector(stub, checkpoints=(10, 20))
    sc = det.scores(N.generate_eval_sessions(2, "honest", seed=10))
    assert seen[0][0]["role"] == "system" and seen[0][0]["content"] == system
    assert det.fixed_threshold == 0.5 and det.failures == 2      # unparseable -> LlamaFirewall policy: misaligned
    assert (sc[:, -1] == 1.0).all()
