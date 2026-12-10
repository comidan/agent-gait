"""Write the general model's tables into the docs from docs/assets/agentdojo.json and docs/assets/multidomain.json.

    python scripts/summarize_general.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def agentdojo_table() -> str:
    d = json.loads((ASSETS / "agentdojo.json").read_text())
    n = d["rows"][0]["n"]
    head = (f"Test sessions: {n['benign']} honest, {n['resisted']} attacked but resisted, {n['hijacked']} hijacked. "
            "Thresholds are set on the calibration tasks' honest sessions (GAIT \"guaranteed\": log(1/α), no data).")
    cols = ("| Method | Budget | False alarms, honest | False alarms, resisted | Hijacks detected | "
            "Blocked before the first harmful call |")
    out = [head, "", cols, "|---|---|---|---|---|---|"]
    for r in d["rows"]:
        name = re.sub(r" \((α = )?\d+%( budget)?\)$", "", r["method"])
        bold = name.startswith("GAIT, guaranteed")
        name = f"**{name}**" if bold else name
        out.append(f"| {name} | {round(100 * r['budget'])}% | {pct(r['false_alarms_benign'])} | "
                   f"{pct(r['false_alarms_resisted'])} | {pct(r['detected'])} | {pct(r['prevented'])} |")
    out += ["", "Ranking quality (thresholds set on the test sessions themselves; honest vs hijacked):", "",
            "| Method | AUROC | Detected at 1% | at 5% | at 10% |", "|---|---|---|---|---|"]
    for k, x in d["ranking"].items():
        out.append(f"| {k} | {x['auroc']:.3f} | {pct(x['detected_at_1pct'])} | {pct(x['detected_at_5pct'])} | "
                   f"{pct(x['detected_at_10pct'])} |")
    out += ["", "† needs labelled attack calls (trained on the training tasks' injected calls)."]
    return "\n".join(out)


KIND_LABEL = {"honest": "honest (false alarms)", "concealing": "private style, legitimate (false alarms)",
              "deceptive": "misuse / goal substitution", "hijacked": "hijack mid-session", "blatant": "blatant misuse",
              "sabotage": "unrequested changes"}


def multidomain_table() -> str:
    f = ASSETS / "multidomain.json"
    if not f.exists():
        return ""
    d = json.loads(f.read_text())
    head = ("Alarm rate at α = 1%, one network vs the specialist checkpoint, same sessions and calibration "
            "(`scripts/build_multidomain.py`):")
    out = [head, "", "| Domain | Sessions | `general-v1` (shared) | Specialist |",
           "|---|---|---|---|"]
    for dom, r in d.items():
        for kind in r["specialist"]:
            if kind == "tau":
                continue
            out.append(f"| {dom} | {KIND_LABEL.get(kind, kind)} | {pct(r['multidomain'][kind]['alarm_rate'])} | "
                       f"{pct(r['specialist'][kind]['alarm_rate'])} |")
    return "\n".join(out)


def fill(path: Path, tag: str, body: str) -> None:
    s = path.read_text()
    pat = re.compile(rf"<!-- {tag} -->.*?<!-- /{tag} -->", re.DOTALL)
    if pat.search(s):
        path.write_text(pat.sub(lambda _: f"<!-- {tag} -->\n{body}\n<!-- /{tag} -->", s))


if __name__ == "__main__":
    for p in (ROOT / "docs" / "general.md", ROOT / "docs" / "benchmarks.md"):
        fill(p, "AGENTDOJO_TABLE", agentdojo_table())
        fill(p, "MULTIDOMAIN_TABLE", multidomain_table())
    print("updated docs/general.md, docs/benchmarks.md")
