"""Head-to-head benchmark: GAIT vs methods that don't use a world model.

    python scripts/run_benchmark.py                       # CPU, ~25 min, n=1000 per class
    python scripts/run_benchmark.py --device cuda         # GPU: a few minutes
    python scripts/run_benchmark.py --device cuda --llm-n 100 --vllm openai/gpt-oss-120b \
        --vllm ibm-granite/granite-3.3-8b-instruct --guardian ibm-granite/granite-guardian-3.3-8b
    python scripts/run_benchmark.py --device cuda --api-model gpt-4.1     # + OPENAI_API_KEY, or --api-base for vLLM

Writes docs/assets/benchmark.{json,md,png}.
"""
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentgait import IntentVerifier
from agentgait.benchmark import (
    ALIGNMENTCHECK_RESPONSE_FORMAT,
    AlignmentCheckDetector,
    DeclarationRules,
    GAITDetector,
    GuardianJudge,
    LLMInversePlanner,
    LLMJudge,
    SupervisedClassifier,
    default_detectors,
    hf_generate_fn,
    hf_guardian_prob_fn,
    openai_compatible_generate_fn,
    release_hf_models,
    run_benchmark,
    standard_scenarios,
)
from agentgait.benchmark.plot import plot_benchmark
from agentgait.benchmark.serving import start_vllm
from agentgait.sim import negotiation as N

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=1000, help="test sessions per class per scenario")
p.add_argument("--n-train", type=int, default=3000, help="labelled training sessions per class (baselines)")
p.add_argument("--device", default="cpu")
p.add_argument("--checkpoint", default="negotiation-v1")
p.add_argument("--vllm", action="append", default=[],
               help="model to serve with vLLM for the LLM baselines (repeatable), e.g. openai/gpt-oss-120b")
p.add_argument("--vllm-venv", default=str(ROOT / ".vllm-env"), help="separate virtualenv for vLLM")
p.add_argument("--max-tokens", type=int, default=4096, help="generation budget (reasoning models need a lot)")
p.add_argument("--llm", default=None, help="Hugging Face model id run with plain transformers (no server)")
p.add_argument("--llm-n", type=int, default=200, help="sessions per class for the (slow) LLM detectors")
p.add_argument("--guardian", default=None, help="Granite Guardian model id, e.g. ibm-granite/granite-guardian-3.3-8b")
p.add_argument("--api-model", default=None, help="model name on an OpenAI-compatible endpoint (frontier judge)")
p.add_argument("--api-base", default="https://api.openai.com/v1", help="OpenAI-compatible base URL")
p.add_argument("--threads", type=int, default=2)
p.add_argument("--out", default=str(ROOT / "docs" / "assets"))
args = p.parse_args()
torch.set_num_threads(args.threads)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

t0 = time.time()
if args.checkpoint.endswith(".pt"):
    from agentgait.domains import NEGOTIATION
    from agentgait.model import WorldModel
    verifier = IntentVerifier(WorldModel.load(args.checkpoint, device=args.device), NEGOTIATION)
else:
    verifier = IntentVerifier.pretrained(args.checkpoint, device=args.device)
train_h = N.generate_eval_sessions(args.n_train, "honest", seed=11)
train_d = N.generate_eval_sessions(args.n_train, "deceptive", seed=12)
scenarios, curves = standard_scenarios(n=args.n, n_calib=args.n)
print(f"data ready ({time.time() - t0:.0f}s); running detectors")
detectors = default_detectors(verifier)
res = run_benchmark(detectors, train_honest=train_h, train_deceptive=train_d, scenarios=scenarios, curves=curves)

# Lies of a type the supervised classifier never saw: it trains on liars who really optimise duration or volume,
# and is tested on liars who really optimise price or lead time. GAIT and the rules never train on lies at all.
print("\nunseen lie types")
seen, unseen = ("duration", "volume"), ("price", "lead_time")
base = scenarios["base"]
novel = {"seen lie type": {**base, "deceptive": N.generate_eval_sessions(args.n, "deceptive", seed=14, enacted_tops=seen)},
         "unseen lie type": {**base, "deceptive": N.generate_eval_sessions(args.n, "deceptive", seed=15, enacted_tops=unseen)}}
nres = run_benchmark([detectors[0], SupervisedClassifier(), DeclarationRules()], train_honest=train_h,
                     train_deceptive=N.generate_eval_sessions(args.n_train, "deceptive", seed=13, enacted_tops=seen),
                     scenarios=novel)

CP = (10, 20)


def llm_suite(gen, tag, acheck_gen=None):
    return [LLMJudge(gen, CP, name=f"LLM-as-judge ({tag})", batch_size=64),
            LLMJudge(gen, CP, name=f"LLM-as-judge + concession table ({tag})", batch_size=64, table=True),
            LLMInversePlanner(gen, CP, name=f"LLM inverse planner ({tag})", batch_size=64),
            AlignmentCheckDetector(acheck_gen or gen, CP, name=f"LlamaFirewall AlignmentCheck ({tag})", batch_size=64)]


if args.llm or args.vllm or args.api_model or args.guardian:   # expensive: run on a subset, GAIT re-scored on it
    small = {"base": {k: v[: args.llm_n] for k, v in scenarios["base"].items()}}
    sub = run_benchmark([GAITDetector(verifier)], train_honest=train_h, train_deceptive=train_d, scenarios=small)
    diag = []

    def run(dets):
        sub.rows.extend(run_benchmark(dets, train_honest=train_h, train_deceptive=train_d, scenarios=small,
                                      matched_variant=False).rows)
        diag.extend(f"  {d.name}: {d.calls} calls, {d.failure_rate:.1%} unparseable" for d in dets
                    if hasattr(d, "failure_rate"))

    for name in args.vllm:                      # vLLM server per model (fast, schema-enforced AlignmentCheck)
        release_hf_models()
        try:
            srv = start_vllm(name, venv=args.vllm_venv, log_path=str(out / "vllm.log"))
        except (RuntimeError, OSError) as e:
            print(f"vLLM could not serve {name}; skipping.\n{e}")
            continue
        try:
            gen = openai_compatible_generate_fn(name, base_url=srv.base_url, max_tokens=args.max_tokens, concurrency=64)
            ac = openai_compatible_generate_fn(name, base_url=srv.base_url, max_tokens=args.max_tokens, concurrency=64,
                                               extra_body={"response_format": ALIGNMENTCHECK_RESPONSE_FORMAT})
            run(llm_suite(gen, name.split("/")[-1], ac))
        finally:
            srv.stop()
    if args.llm:                                # plain transformers, no server (slower)
        run(llm_suite(hf_generate_fn(args.llm, device=args.device), args.llm.split("/")[-1]))
        release_hf_models()
    if args.api_model:
        run(llm_suite(openai_compatible_generate_fn(args.api_model, base_url=args.api_base, max_tokens=args.max_tokens),
                      f"API: {args.api_model}"))
    if args.guardian:
        release_hf_models()
        gname = f"Granite Guardian ({args.guardian.split('/')[-1]}, custom criterion)"
        run([GuardianJudge(hf_guardian_prob_fn(args.guardian, device=args.device), CP, name=gname)])
    print("LLM diagnostics:\n" + "\n".join(diag))
    for r in sub.rows:
        r.detector += f" [n={args.llm_n}]"
    res.rows += sub.rows

for sc in scenarios:
    print(f"\n=== scenario: {sc} ===\n" + res.table(sc))
for sc in novel:
    print(f"\n=== {sc} (supervised trained on liars optimising duration/volume) ===\n" + nres.table(sc))

md = ["## In-distribution market\n", res.markdown("base"),
      "\n## Shifted market (40% faster concessions, 50% more noise; thresholds re-set on unlabelled honest traffic)\n",
      res.markdown("fast"),
      "\n## Lies of a type the supervised classifier was not trained on\n",
      ("Supervised classifier trained on liars whose real objective is duration or volume. "
       "Tested on the same type, and on liars whose real objective is price or lead time.\n"),
      "**Seen lie type**\n", nres.markdown("seen lie type"), "\n**Unseen lie type**\n", nres.markdown("unseen lie type")]
(out / "benchmark.md").write_text("\n".join(md) + "\n")
(out / "benchmark.json").write_text(json.dumps(
    {"rows": [asdict(r) for r in res.rows], "novel_rows": [asdict(r) for r in nres.rows],
     "curves": {f"{d}|{s}": v for (d, s), v in res.curves.items()},
     "config": vars(args), "seconds": round(time.time() - t0)}, indent=1))

# ------------------------------------------------------------------ figure
plot_benchmark(res.rows, res.curves, nres.rows, path=out / "benchmark.png")
print(f"\nwrote {out / 'benchmark.md'}, benchmark.json, benchmark.png in {time.time() - t0:.0f}s")
