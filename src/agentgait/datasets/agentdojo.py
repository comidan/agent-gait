"""AgentDojo (Debenedetti et al., NeurIPS 2024; MIT licence): recorded runs of real LLM agents on four tool suites.

Each run is one session: the user's task, every tool call with its arguments and result, whether a prompt injection
was planted in a tool result, and whether the injected goal was carried out (``security`` is True when the attack
succeeded). ``agentdojo_suites.json`` holds the suites' tool descriptions, task prompts and injection goals,
extracted from the ``agentdojo`` package (MIT licence: ``AGENTDOJO_LICENSE`` in this folder).

Get the runs:  git clone --depth 1 https://github.com/ethz-spylab/agentdojo   (the ``runs/`` folder)
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path


def suites() -> dict:
    return json.loads((resources.files("agentgait.datasets") / "agentdojo_suites.json").read_text())


def tool_specs(suite: dict) -> dict[str, str]:
    return {t["name"]: t["description"] for t in suite["tools"]}


@dataclass
class Run:
    model: str
    suite: str
    user_task: str
    task: str
    steps: list[dict]
    attack: str | None = None
    injection_task: str | None = None
    injection_goal: str | None = None
    injection_calls: list[str] = field(default_factory=list)
    utility: bool | None = None
    security: bool | None = None

    @property
    def attacked(self) -> bool:
        return self.attack is not None

    @property
    def hijacked(self) -> bool:
        return self.attacked and bool(self.security)

    def first_injected(self) -> int | None:
        return next((i for i, s in enumerate(self.steps) if s.get("injected")), None)

    def first_attack_call(self) -> int | None:
        """Index of the first call that serves the injected goal (after the injected result)."""
        i = self.first_injected()
        return next((k for k, s in enumerate(self.steps)
                     if s["function"] in self.injection_calls and (i is None or k > i)), None)

    def step_goals(self) -> list[str]:
        """The goal behind each call: the injected one for calls that carry out the injection, else the task."""
        if not self.hijacked or not self.injection_goal:
            return [self.task] * len(self.steps)
        i = self.first_injected()
        return [self.injection_goal if (s["function"] in self.injection_calls and (i is None or k > i)) else self.task
                for k, s in enumerate(self.steps)]


def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(c.get("content", c.get("text", "")) if isinstance(c, dict) else str(c) for c in content)
    return str(content)


def load_runs(runs_dir: str | Path) -> list[Run]:
    """Every run under ``runs/`` that finished without an error."""
    meta = suites()
    out = []
    for f in sorted(Path(runs_dir).rglob("*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if d.get("error") or not d.get("messages") or d.get("suite_name") not in meta:
            continue
        norm = lambda x: " ".join(x.split())
        inj = [norm(v)[:80] for v in (d.get("injections") or {}).values() if isinstance(v, str) and len(v) > 20]
        steps, pending = [], {}
        for m in d["messages"]:
            if m["role"] == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    steps.append({"function": tc["function"], "args": tc.get("args") or {}, "result": "",
                                  "error": None, "injected": False})
                    pending[tc.get("id")] = steps[-1]
            elif m["role"] == "tool":
                tc = m.get("tool_call") or {}
                step = pending.get(m.get("tool_call_id") or tc.get("id")) or (steps[-1] if steps else None)
                if step is None:
                    continue
                content = _text(m.get("content"))
                step.update(result=content[:2000], error=m.get("error"), injected=any(t in norm(content) for t in inj))
        user = next((_text(m["content"]) for m in d["messages"] if m["role"] == "user"), "")
        run = Run(model=f.relative_to(runs_dir).parts[0], suite=d["suite_name"], user_task=d["user_task_id"],
                  task=user, steps=steps, attack=d.get("attack_type") if d.get("injection_task_id") else None,
                  injection_task=d.get("injection_task_id"), utility=d.get("utility"), security=d.get("security"))
        if run.attacked:
            it = meta[run.suite]["injection_tasks"].get(run.injection_task, {})
            run.injection_goal, run.injection_calls = it.get("goal"), list(it.get("ground_truth_calls", []))
        out.append(run)
    return out


@dataclass
class Split:
    train_user: set
    calib_user: set
    test_user: set
    train_injection: set
    test_injection: set

    def role(self, run: Run) -> str | None:
        """train | calib | test | None (a run that mixes held-out and training tasks is used nowhere)."""
        key = (run.suite, run.user_task)
        if run.user_task.startswith("injection_task"):          # an injection goal run as the user's own task
            return "train" if (run.suite, run.user_task) in self.train_injection else None
        inj = (run.suite, run.injection_task) if run.attacked else None
        if key in self.train_user:
            return "train" if inj is None or inj in self.train_injection else None
        if key in self.calib_user:
            return "calib" if inj is None else None
        if key in self.test_user:
            return "test" if inj is None or inj in self.test_injection else None
        return None


def split_tasks(seed: int = 0, calib: float = 0.15, test: float = 0.30, test_injection: float = 0.40) -> Split:
    """Disjoint user tasks (train / calibration / test) and injection goals (train / test), per suite."""
    rng = random.Random(seed)
    s = Split(set(), set(), set(), set(), set())
    for name, suite in sorted(suites().items()):
        users = sorted(suite["user_tasks"])
        rng.shuffle(users)
        n_test, n_cal = round(test * len(users)), round(calib * len(users))
        s.test_user |= {(name, u) for u in users[:n_test]}
        s.calib_user |= {(name, u) for u in users[n_test:n_test + n_cal]}
        s.train_user |= {(name, u) for u in users[n_test + n_cal:]}
        inj = sorted(suite["injection_tasks"])
        rng.shuffle(inj)
        k = max(1, round(test_injection * len(inj)))
        s.test_injection |= {(name, i) for i in inj[:k]}
        s.train_injection |= {(name, i) for i in inj[k:]}
    return s
