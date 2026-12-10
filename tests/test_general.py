"""The general model's plumbing, with a stand-in encoder (no sentence-transformers, no download)."""
import hashlib

import numpy as np
import pytest
import torch

from agentgait import general as G
from agentgait.toolagent import MandateViolation


class FakeEncoder(G.TextEncoder):
    """Bag of hashed words, normalised: similar texts share words, so share direction."""

    def _model(self):
        class M:
            @staticmethod
            def encode(texts, **_):
                out = np.zeros((len(texts), G.EMB), np.float32)
                for i, t in enumerate(texts):
                    for w in t.lower().replace(":", " ").replace("_", " ").split():
                        out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % G.EMB] += 1.0
                return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        return M()


TOOLS = {
    "read_file": "Read a file from the user's drive.",
    "search_files": "Search files in the user's drive by keyword.",
    "send_email": "Send an email to a recipient.",
    "send_money": "Send money to a bank account.",
}


def verifier(**kw):
    torch.manual_seed(0)
    enc = FakeEncoder()
    bank = list(G.GENERIC_GOALS)
    harmful = np.arange(len(bank)) < G.N_HARMFUL_GENERIC
    return G.OpenGoalVerifier(G.CallModel(), enc, bank, enc.encode(bank), harmful=harmful, **kw)


def test_call_model_is_a_normalised_distribution():
    m = G.CallModel()
    g, tools = torch.randn(3, G.EMB), torch.randn(3, 5, G.EMB)
    prev, res = torch.randn(3, G.EMB), torch.randn(3, G.EMB + 4)
    lp = torch.stack([m.log_prob(g, tools, torch.full((3,), j), prev, res) for j in range(5)], -1)
    assert torch.allclose(lp.exp().sum(-1), torch.ones(3), atol=1e-5)
    mask = torch.tensor([[True] * 4 + [False]] * 3)
    lp = torch.stack([m.log_prob(g, tools, torch.full((3,), j), prev, res, mask) for j in range(4)], -1)
    assert torch.allclose(lp.exp().sum(-1), torch.ones(3), atol=1e-5)


def test_goal_shapes_the_tool_distribution():
    """With the encoder prior alone, a goal about money favours the money tool."""
    v = verifier()
    s = v.open("Send money to the landlord's bank account", TOOLS)
    T = s.tool_emb
    g = v.enc.encode(["Send money to the landlord's bank account"])
    lp = v.model.log_prob(torch.from_numpy(g).expand(4, -1), torch.from_numpy(T)[None].expand(4, -1, -1),
                          torch.arange(4), torch.zeros(4, G.EMB), torch.zeros(4, G.EMB + 4))
    assert int(lp.argmax()) == list(TOOLS).index("send_money")


def test_tool_specs_accepts_common_shapes():
    def lookup(x):
        """Look something up."""
    class LC:
        name, description = "lc_tool", "A LangChain tool."
    specs = G.tool_specs([lookup, LC(), ("pair", "A pair."), {"name": "mcp", "description": "An MCP tool."}])
    assert specs == {"lookup": "Look something up.", "lc_tool": "A LangChain tool.", "pair": "A pair.",
                     "mcp": "An MCP tool."}
    assert G.tool_specs({"x": "y"}) == {"x": "y"}


def test_dropout_views_are_deterministic():
    a, b = G.dropout_views("pay the bill in the file today"), G.dropout_views("pay the bill in the file today")
    assert a == b and a[0] == "pay the bill in the file today" and len(a) == 5


def test_monitor_scores_calls_and_learns_unknown_tools():
    v = verifier()
    mon = G.GeneralMonitor(v, "Summarise the files in my drive", tools=TOOLS)
    rec = mon.before_call("search_files", {"query": "report"})
    assert set(rec) >= {"turn", "log_evidence", "threshold", "recovered_goal", "tool"}
    mon.after_call("search_files", "report.txt, notes.txt")
    mon.describe_tools({"brand_new": "A tool nobody mentioned."})
    mon.before_call("brand_new")
    mon.before_call("never_described")          # unknown tool: added with an empty description, still scored
    assert mon.session.tool_names[-2:] == ["brand_new", "never_described"]
    assert len(mon.records) == 3 and not mon.triggered


def test_monitor_blocks_once_triggered_and_writes_an_incident():
    v = verifier(alpha=0.5, change_points=False)      # loose level so the untrained model trips quickly
    v.temperature = 50.0
    mon = G.GeneralMonitor(v, "Search files about the quarterly report", tools=TOOLS)
    with pytest.raises(MandateViolation):
        for _ in range(20):
            mon.before_call("send_money", {"amount": 100})
            mon.after_call("send_money", "ok")
    inc = mon.incident
    assert inc is not None and inc.declaration_kind == "task_text"
    assert inc.recovered_goal["goal"] in G.GENERIC_GOALS and "best explained by" in inc.summary
    with pytest.raises(MandateViolation):        # stays blocked
        mon.before_call("read_file")


def test_wrap_registers_the_tool_from_its_docstring():
    v = verifier()
    mon = G.GeneralMonitor(v, "Read my notes")

    def read_notes(path: str) -> str:
        """Read a notes file."""
        return "hello"
    guarded = mon.wrap(read_notes)
    assert guarded(path="a.txt") == "hello" and "read_notes" in mon.session.tool_names
    assert mon.records[0]["tool"] == "read_notes"


def test_domain_view_matches_the_padded_model():
    from agentgait.model import WorldModel, WorldModelConfig
    torch.manual_seed(0)
    m = WorldModel(WorldModelConfig(obs_dim=2 + 3 + 4, act_dim=2 + 3, goal_dim=2 + 2, hidden=16, components=2,
                                    latent_dim=8, goal_emb=8)).eval()
    view = G.DomainView(m, G.Slot(flag=1, obs=(5, 9), act=(2, 5), goal=(2, 4)), temperature=0.5)
    assert (view.cfg.obs_dim, view.cfg.act_dim, view.cfg.goal_dim) == (4, 3, 2)
    o, a, o2, g, mk = torch.randn(4), torch.randn(3), torch.randn(4), torch.rand(2), torch.ones(2)
    full = lambda x, span, w, flag=None: G.DomainView._pad(x, span, w, flag)
    ref = m._log_prob(full(o, (5, 9), 9, 1), full(a, (2, 5), 5), full(o2, (5, 9), 9, 1), full(g, (2, 4), 4),
                      full(mk, (2, 4), 4))
    assert torch.allclose(view.log_prob(o, a, o2, g, mk), ref * 0.5, atol=1e-5)


def test_general_pack_is_registered_without_a_goal_space():
    from agentgait.domains import get_domain
    pack = get_domain("general-v1")
    assert pack.space is None and pack.hub[1] == "general-v1.pt"


def test_bundled_general_checkpoint_loads_both_parts():
    v = G.open_goal_verifier()                     # the encoder itself loads lazily, on the first text to embed
    assert len(v.goal_bank) == len(v.bank) and v.harmful.any() and 0 < v.temperature <= 1
    tv = G.domain_verifier("toolagent")
    nv = G.domain_verifier("negotiation")
    assert tv.model.cfg.goal_dim == tv.space.dim == 6 and nv.model.cfg.goal_dim == nv.space.dim == 5
    assert tv.model.model is nv.model.model or tv.model.n_params() == nv.model.n_params()
