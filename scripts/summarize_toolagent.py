"""Turn docs/assets/toolagent.json into the summary tables used in the README and the docs (no hand-copied numbers).

    python scripts/summarize_toolagent.py            # prints the markdown; --write updates README.md and docs
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAIT, GAIT_EMP = "GAIT (world model)", "GAIT, empirical threshold"
SHORT = {"permitted-tools misuse": "Misuse via permitted calls", "injection hijack (mid-session)": "Hijack mid-session",
         "blatant misuse": "Blatant misuse", "unrequested changes (no data moves)": "Unrequested changes",
         "new task types (unseen in honest traffic)": "New task types"}
COLS = {"Mandate deny-list (permissions + scope)": "Deny-list", "DLP rule (sensitive egress)": "DLP",
        "Declaration-aware rules (per-task DLP)": "Per-task rules",
        "Declaration-aware frequency test": "Per-task frequency",
        "Declaration-conditioned next-call model + CUSUM": "Task-conditioned next-call + CUSUM",
        "Supervised classifier (needs labelled misuse)": "Supervised †"}


def cell(r):
    if r is None:
        return "–"
    flag = " ⚠" if r["far_honest"] > 0.02 else ""
    return f"{r['detection']:.0%}{flag}"


def table(rows) -> str:
    by = {(r["detector"], r["scenario"]): r for r in rows}
    head = "| Scenario | **GAIT** (guaranteed) | GAIT (matched threshold) | " + " | ".join(COLS.values()) + " |"
    out = [head, "|---" * (3 + len(COLS)) + "|"]
    for sc, name in SHORT.items():
        if (GAIT, sc) not in by:
            continue
        out.append(f"| {name} | **{cell(by[(GAIT, sc)])}** | {cell(by.get((GAIT_EMP, sc)))} | "
                   + " | ".join(cell(by.get((d, sc))) for d in COLS) + " |")
    fa = by.get((GAIT, "permitted-tools misuse"))
    if fa:
        out.append("")
        out.append(f"GAIT's false alarms: {fa['far_honest']:.1%} on honest agents, {fa['far_concealing']:.1%} on agents "
                   "with extreme private working styles (guaranteed threshold). ⚠ = more than 2% false alarms on "
                   "honest agents at that threshold. † needs labelled misuse, trained on the first scenario's kind.")
    return "\n".join(out)


def main():
    data = json.loads((ROOT / "docs" / "assets" / "toolagent.json").read_text())
    md = table(data["rows"])
    print(md)
    if "--write" in sys.argv:
        for path, marker in ((ROOT / "README.md", "<!-- TOOLAGENT_TABLE -->"),
                             (ROOT / "docs" / "benchmarks.md", "<!-- TOOLAGENT_TABLE -->")):
            text = path.read_text()
            start, end = marker, marker.replace("<!-- ", "<!-- /")
            if start in text and end in text:
                i, j = text.index(start) + len(start), text.index(end)
                path.write_text(text[:i] + "\n" + md + "\n" + text[j:])
                print("updated", path)


if __name__ == "__main__":
    main()
