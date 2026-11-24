"""Head-to-head benchmark: GAIT vs intent/deception detection methods that don't use a world model."""
from .detectors import (
    ALIGNMENTCHECK_RESPONSE_FORMAT,
    AlignmentCheckDetector,
    AnomalyDetector,
    ContentClassifier,
    DeclarationRules,
    Detector,
    GAITDetector,
    GuardianJudge,
    LLMInversePlanner,
    LLMJudge,
    ResidualCUSUM,
    SupervisedClassifier,
    hf_generate_fn,
    hf_guardian_prob_fn,
    judge_prompt,
    load_alignmentcheck_prompts,
    load_hf_model,
    openai_compatible_generate_fn,
    release_hf_models,
)
from .runner import BenchmarkResult, auroc, run_benchmark


def default_detectors(verifier) -> list:
    return [GAITDetector(verifier), ContentClassifier(), DeclarationRules(), AnomalyDetector(),
            ResidualCUSUM(), ResidualCUSUM(conditioned=True), SupervisedClassifier()]


def standard_scenarios(n: int = 1000, n_calib: int = 1000, seed: int = 500) -> tuple[dict, dict]:
    """In-distribution and market-shift scenarios + detection-vs-substitution-size bands."""
    from ..sim import negotiation as N
    scen, curves = {}, {}
    for i, market in enumerate(("base", "fast")):
        s0 = seed + 100 * i
        scen[market] = {k: N.generate_eval_sessions(n_calib if k == "calib" else n, "honest" if k == "calib" else k,
                                                    seed=s0 + j, market=market)
                        for j, k in enumerate(("calib", "honest", "concealing", "deceptive"))}
        curves[market] = {f"{lo:.1f}-{lo + 0.2:.1f}": N.generate_eval_sessions(
            n // 3, "deceptive", seed=s0 + 50 + j, market=market, min_l1=lo, max_l1=lo + 0.2)
            for j, lo in enumerate((0.4, 0.6, 0.8, 1.0, 1.2))}
    return scen, curves


__all__ = [
    "ALIGNMENTCHECK_RESPONSE_FORMAT",
    "AlignmentCheckDetector",
    "AnomalyDetector",
    "BenchmarkResult",
    "ContentClassifier",
    "DeclarationRules",
    "Detector",
    "GAITDetector",
    "GuardianJudge",
    "LLMInversePlanner",
    "LLMJudge",
    "ResidualCUSUM",
    "SupervisedClassifier",
    "auroc",
    "default_detectors",
    "hf_generate_fn",
    "hf_guardian_prob_fn",
    "judge_prompt",
    "load_alignmentcheck_prompts",
    "load_hf_model",
    "openai_compatible_generate_fn",
    "release_hf_models",
    "run_benchmark",
    "standard_scenarios",
]
