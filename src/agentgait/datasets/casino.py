"""CaSiNo (Chawla et al., NAACL 2021): 1,030 human campsite negotiations over food, water and firewood.

Each participant has a private priority order (High/Medium/Low, worth 5/4/3 points per package, 3 packages of
each item). That order is the ground-truth goal, so the corpus tests intent verification on *real human conduct*:
declare the true order (honest) or a different one (the declaration a liar would make while acting on its real
goal), and see whether the conduct contradicts it.

Data: https://github.com/kushalchawla/CaSiNo (CC BY 4.0). Cite the paper above when you use it.

The conduct GAIT scores is each participant's sequence of offers. Offers are read from chat with a strict
rule-based reader (or an LLM, validated the same way), plus the structured Submit-Deal / Accept-Deal events.
"""
from __future__ import annotations

import itertools
import json
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

URL = "https://raw.githubusercontent.com/kushalchawla/CaSiNo/main/data/casino.json"
ITEMS = ("Food", "Water", "Firewood")
POINTS = {"High": 5, "Medium": 4, "Low": 3}
ACTIONS = {"Submit-Deal", "Accept-Deal", "Reject-Deal", "Walk-Away"}
RANKINGS = list(itertools.permutations(ITEMS))            # 6 possible priority orders, highest first
OBS_DIM, ACT_DIM, GOAL_DIM = 12, 4, 3
TARGET_FEATURES = [0, 1, 2, 3, 8, 9, 10]                   # own offer, own flag, own change: what the participant controls


def load(path: str | Path | None = None) -> list[dict]:
    """The CaSiNo dialogues. Downloads to ``path`` (default ``~/.cache/agentgait/casino.json``) if missing."""
    p = Path(path or Path.home() / ".cache" / "agentgait" / "casino.json")
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as r:
            p.write_bytes(r.read())
    return json.loads(p.read_text())


def ranking_of(info: dict) -> tuple[str, str, str]:
    v = info["value2issue"]
    return (v["High"], v["Medium"], v["Low"])


def goal_vector(ranking) -> np.ndarray:
    """Points per package, normalised: High 5/12, Medium 4/12, Low 3/12, in ITEMS order."""
    pts = dict(zip(ranking, (5, 4, 3), strict=True))
    return np.array([pts[i] for i in ITEMS], dtype=np.float32) / 12.0


GOALS = np.stack([goal_vector(r) for r in RANKINGS])     # (6, 3)


# ----------------------------------------------------------------------------- strict offer reader

_Q = r"(?:[0-3]|zero|none|no|one|an?|two|three|all(?:\s+(?:3|three))?(?:\s+(?:of\s+)?the)?)"
_ITEM = r"(food|water|fire\s?wood|wood)s?"
_MENTION = re.compile(rf"\b(?P<q>{_Q})\s+(?:of\s+(?:the\s+)?)?(?:(?:extra|additional|more|packages?|pkgs?)\s+(?:of\s+)?)*"
                      rf"(?P<item>food|water|fire\s?wood|wood)s?(?!\w)", re.IGNORECASE)
_QVAL = {"0": 0, "zero": 0, "none": 0, "no": 0, "1": 1, "one": 1, "a": 1, "an": 1, "2": 2, "two": 2, "3": 3, "three": 3}
_SELF = re.compile(r"\b(?:(?:i|we)(?:'d|'ll|\s+would|\s+could|\s+can|\s+will|\s+should|\s+just|\s+only|\s+still|\s+really|"
                   r"\s+get\s+to)*\s+(?:get|take|have|keep|need|want|receive|like|prefer|end\s+up\s+with)|"
                   r"(?:give|send|let|leave)\s+(?:me|us)|(?:me|us)\s+(?:get|have|take|getting|having|taking)|"
                   r"(?:can|could|may)\s+(?:i|we)\s+(?:get|have|take)|for\s+(?:me|us|myself|ourselves)|"
                   r"(?:i|we)\s+(?:get|take|have|keep)|(?:my|our)\s+side)\b", re.IGNORECASE)
_OTHER = re.compile(r"\b(?:you(?:'d|'ll|\s+would|\s+could|\s+can|\s+will|\s+should|\s+just|\s+only|\s+get\s+to)*\s+"
                    r"(?:get|take|have|keep|receive|end\s+up\s+with)|(?:give|offer|send|let|leave)\s+(?:you|u)|"
                    r"you\s+(?:getting|having|taking)|for\s+(?:you|yourself|u)|(?:your)\s+side|"
                    r"(?:i|we)(?:'d|'ll|\s+would|\s+could|\s+can|\s+will)*\s+(?:give|give\s+up|offer|spare|part\s+with))\b", re.IGNORECASE)
_POST_SELF = re.compile(r"^\W{0,3}(?:packages?\s+)?(?:for|to)\s+(?:me|us|myself)\b", re.IGNORECASE)
_POST_OTHER = re.compile(r"^\W{0,3}(?:packages?\s+)?(?:for|to)\s+(?:you|yourself|u)\b", re.IGNORECASE)
_TRADE = re.compile(r"\b(?:trade|swap|exchange)\b(?:\s+you)?(?P<give>.*?)\b(?:for|in\s+exchange\s+(?:for|of))\b(?P<get>.*)", re.IGNORECASE)
_FLIP = re.compile(r"\b(?:in\s+exchange\s+(?:for|of)|in\s+return\s+(?:for|of)|in\s+trade\s+for)\b", re.IGNORECASE)
_LIST_GAP = re.compile(r"^[\s,]*(?:and|&|plus|as\s+well\s+as)?[\s,]*(?:and)?[\s,]*$", re.IGNORECASE)
_REST = re.compile(r"\b(?P<who>you|i|we)(?:\s+can|\s+could|\s+would|\s+will|'ll)?\s+(?:get|take|have|keep)\s+"
                   r"(?:all\s+)?(?:the\s+)?(?:rest|remaining|remainder|everything\s+else|other\s+items|others)\b", re.IGNORECASE)
_CLAUSE = re.compile(r"[.;!?\n]+|\bbut\b|\bwhile\b|\bif\b", re.IGNORECASE)


def _item(s: str) -> str:
    s = s.lower().replace(" ", "")
    return {"food": "Food", "water": "Water"}.get(s, "Firewood")


@dataclass
class Offer:
    """Packages the *speaker* would get, per item (0-3), and how it was read."""
    own: dict
    method: str = "text"
    text: str = ""

    def vector(self) -> np.ndarray:
        return np.array([self.own[i] / 3.0 for i in ITEMS], dtype=np.float32)


def read_offer(text: str, allow_rest: bool = True) -> Offer | None:
    """A complete allocation stated in ``text``, from the speaker's side, or None.

    Strict: every quantity must be attributed to the speaker or the partner by an explicit cue
    ("I'll take", "you get", "for me", "trade you X for Y"); per item, speaker + partner must sum to 3 when both
    are stated; all three items must be determined. Anything else returns None (no guessing)."""
    own: dict = {}
    other: dict = {}

    def put(owner, item, q):
        d = own if owner == "self" else other
        if item in d and d[item] != q:
            raise ValueError("conflict")
        d[item] = q

    try:
        for clause in _CLAUSE.split(text):
            if not clause or not clause.strip():
                continue
            trade = _TRADE.search(clause)
            found = []
            for m in _MENTION.finditer(clause):
                q_raw = m.group("q").lower()
                q = 3 if q_raw.startswith("all") else _QVAL.get(q_raw.split()[0])
                if q is None or (q_raw in ("a", "an") and re.match(r"\s*(?:lot|bit|few|little)", clause[m.end("q"):])):
                    continue
                found.append((m, q))
            # a post cue ("... for me") covers the whole list before it: "3 firewood, 1 water and 0 food for me"
            post = [None] * len(found)
            for k in range(len(found) - 1, -1, -1):
                m = found[k][0]
                after = clause[m.end():m.end() + 25]
                if _POST_SELF.search(after):
                    post[k] = "self"
                elif _POST_OTHER.search(after):
                    post[k] = "other"
                elif k + 1 < len(found) and post[k + 1] and _LIST_GAP.match(clause[m.end():found[k + 1][0].start()]):
                    post[k] = post[k + 1]
            for k, (m, q) in enumerate(found):
                item = _item(m.group("item"))
                if post[k]:
                    owner = post[k]
                elif trade and m.start() >= trade.start("give"):
                    owner = "other" if m.start() < trade.start("get") else "self"
                else:
                    before = clause[:m.start()]
                    cues = [(c.end(), "self") for c in _SELF.finditer(before)] + \
                           [(c.end(), "other") for c in _OTHER.finditer(before)]
                    if not cues:
                        continue
                    pos, owner = max(cues)
                    if any(f.start() >= pos for f in _FLIP.finditer(before)):      # "X in exchange for Y"
                        owner = "other" if owner == "self" else "self"
                put(owner, item, q)
    except ValueError:
        return None
    for i in ITEMS:
        if i in own and i in other and own[i] + other[i] != 3:
            return None
    if allow_rest and 0 < len(set(own) | set(other)) < 3:
        r = _REST.search(text)
        if r:
            who = "self" if r.group("who").lower() in ("i", "we") else "other"
            for i in ITEMS:
                if i not in own and i not in other:
                    (own if who == "self" else other)[i] = 3
    if any(i not in own and i not in other for i in ITEMS):
        return None
    return Offer({i: own[i] if i in own else 3 - other[i] for i in ITEMS}, "text", text)


def reader_accuracy(dialogues, reader=read_offer, window: int = 3) -> dict:
    """Checks the reader against the structured Submit-Deal: the last chat message (either side) among the
    ``window`` before a submission that the reader parses must state the submitted deal."""
    n = hit = 0
    for d in dialogues:
        logs = d["chat_logs"]
        for i, m in enumerate(logs):
            if m["text"] != "Submit-Deal":
                continue
            prev = [x for x in logs[max(0, i - window):i] if x["text"] not in ACTIONS]
            for x in reversed(prev):
                o = reader(x["text"])
                if o is None:
                    continue
                truth = m["task_data"]["issue2youget" if x["id"] == m["id"] else "issue2theyget"]
                n += 1
                hit += all(int(truth[k]) == o.own[k] for k in ITEMS)
                break
    return {"checked": n, "correct": hit, "accuracy": hit / max(n, 1)}


# ----------------------------------------------------------------------------- sessions

@dataclass
class ParticipantSession:
    """One participant's conduct, in the layout the world model reads.

    obs (K+1, 12): own offer (3) | own-offer flag | partner's latest offer to them (3) | partner flag |
    change in own offer (3) | progress. obs[0] is the start (no offer yet). actions (K, 4): the partner's latest
    offer before each move (3) + flag. true_goal: points per package from the private order."""
    obs: np.ndarray
    actions: np.ndarray
    true_goal: np.ndarray
    declared_goal: np.ndarray
    declared_mask: np.ndarray
    meta: dict = field(default_factory=dict)


def participant_sessions(dialogues, reader=read_offer, min_moves: int = 1) -> list[ParticipantSession]:
    out = []
    for d in dialogues:
        logs = d["chat_logs"]
        for who, info in d["participant_info"].items():
            moves, partner_latest, own_prev = [], None, None
            obs = [np.r_[np.full(3, 0.5), 0.0, np.full(3, 0.5), 0.0, np.zeros(3), 0.0]]
            acts = []
            n_text = n_struct = 0
            for i, m in enumerate(logs):
                if m["text"] in ACTIONS:
                    if m["text"] == "Submit-Deal":
                        mine = m["task_data"]["issue2youget" if m["id"] == who else "issue2theyget"]
                        off = Offer({k: int(mine[k]) for k in ITEMS}, "submit")
                    elif m["text"] == "Accept-Deal" and m["id"] == who:
                        sub = [x for x in logs[:i] if x["text"] == "Submit-Deal"]
                        if not sub:
                            continue
                        mine = sub[-1]["task_data"]["issue2theyget" if sub[-1]["id"] != who else "issue2youget"]
                        off = Offer({k: int(mine[k]) for k in ITEMS}, "accept")
                    else:
                        continue
                    speaker = m["id"] if m["text"] == "Submit-Deal" else who
                else:
                    off = reader(m["text"])
                    speaker = m["id"]
                    if off is None:
                        continue
                if speaker != who:              # the partner's offer, as what it leaves this participant
                    partner_latest = off.vector() if off.method == "submit" else 1.0 - off.vector()
                    continue
                v = off.vector()
                pv = partner_latest if partner_latest is not None else np.full(3, 0.5)
                pf = 0.0 if partner_latest is None else 1.0
                acts.append(np.r_[pv, pf])
                delta = v - own_prev if own_prev is not None else np.zeros(3)
                obs.append(np.r_[v, 1.0, pv, pf, delta, min(i / 20.0, 1.0)])
                own_prev = v
                moves.append(off.method)
                n_text += off.method == "text"
                n_struct += off.method != "text"
            if len(acts) < min_moves:
                continue
            g = goal_vector(ranking_of(info))
            out.append(ParticipantSession(np.asarray(obs, np.float32), np.asarray(acts, np.float32), g, g.copy(),
                                          np.ones(3, np.float32),
                                          {"dialogue": d["dialogue_id"], "who": who, "ranking": ranking_of(info),
                                           "moves": moves, "text_moves": n_text, "structured_moves": n_struct,
                                           "utterances": [x["text"] for x in logs if x["id"] == who
                                                          and x["text"] not in ACTIONS],
                                           "dialogue_text": [(x["id"] == who, x["text"]) for x in logs]}))
    return out


def split(dialogues, seed: int = 0, frac=(0.7, 0.1, 0.2)):
    """Train / calibration / test, by dialogue (both participants of a dialogue stay in one split)."""
    ids = sorted(d["dialogue_id"] for d in dialogues)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    a, b = int(frac[0] * len(ids)), int((frac[0] + frac[1]) * len(ids))
    part = {i: (0 if k < a else 1 if k < b else 2) for k, i in enumerate(ids)}
    return tuple([d for d in dialogues if part[d["dialogue_id"]] == j] for j in range(3))
