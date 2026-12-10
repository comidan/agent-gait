"""Pretrained weights from the Hugging Face Hub, with the bundled copy as the offline fallback."""
import pickle
import warnings
from importlib import resources

import pytest
import torch

from agentgait.domains import get_domain


def _bundled(filename: str) -> str:
    with resources.as_file(resources.files("agentgait") / "assets" / filename) as p:
        return str(p)


@pytest.fixture
def fake_hub(monkeypatch):
    """Stand-in for huggingface_hub.hf_hub_download that records calls and serves the bundled files."""
    hub = pytest.importorskip("huggingface_hub")
    calls = []

    def download(repo_id, filename, revision=None, **kw):
        calls.append((repo_id, filename, revision))
        return _bundled(filename)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    monkeypatch.delenv("GAIT_WEIGHTS", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    return calls


def test_bundled_packs_point_at_the_hub():
    for name in ("negotiation-v1", "toolagent-v1"):
        pack = get_domain(name)
        assert pack.hub == ("comidan/GAIT", f"{name}.pt")
        assert pack.hub_revision and len(pack.hub_revision) == 40          # pinned to a commit


def test_auto_prefers_the_hub(fake_hub):
    model = get_domain("toolagent-v1").load_model()
    pack = get_domain("toolagent-v1")
    assert fake_hub == [("comidan/GAIT", "toolagent-v1.pt", pack.hub_revision)]
    assert model.meta["source"] == f"hf://comidan/GAIT/toolagent-v1.pt@{pack.hub_revision}"


def test_bundled_never_touches_the_network(fake_hub, monkeypatch):
    monkeypatch.setenv("GAIT_WEIGHTS", "bundled")
    model = get_domain("negotiation-v1").load_model()
    assert fake_hub == []
    assert model.meta["source"] == "agentgait:assets/negotiation-v1.pt"


def test_falls_back_to_bundled_when_the_hub_fails(monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.delenv("GAIT_WEIGHTS", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    def offline(**kw):
        raise OSError("no network")

    monkeypatch.setattr(hub, "hf_hub_download", offline)
    with pytest.warns(RuntimeWarning, match="bundled weights"):
        model = get_domain("toolagent-v1").load_model()
    assert model.meta["source"].startswith("agentgait:")
    with pytest.raises(OSError):
        get_domain("toolagent-v1").load_model(source="hub")


def test_offline_flag_skips_the_download(fake_hub, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        get_domain("toolagent-v1").load_model()
    assert fake_hub == []


def test_weights_for_another_goal_space_are_refused(fake_hub, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(hub, "hf_hub_download", lambda **kw: _bundled("negotiation-v1.pt"))   # wrong file
    with pytest.raises(ValueError, match="goal_dim"):
        get_domain("toolagent-v1").load_model(source="hub")


def test_checkpoints_load_as_data_only(tmp_path):
    """A checkpoint that tries to run code on load is rejected."""
    class Payload:
        def __reduce__(self):
            return (print, ("pwned",))
    bad = tmp_path / "bad.pt"
    ck = torch.load(_bundled("toolagent-v1.pt"), map_location="cpu", weights_only=True)
    ck["extra"] = Payload()
    torch.save(ck, bad)
    from agentgait.model import WorldModel
    with pytest.raises(pickle.UnpicklingError):
        WorldModel.load(str(bad))


def test_unknown_source_is_an_error():
    with pytest.raises(ValueError, match="weights source"):
        get_domain("toolagent-v1").load_model(source="s3")


def test_save_writes_plain_data_that_loads_safely(tmp_path):
    import numpy as np

    from agentgait.model import WorldModel
    model = WorldModel.load(_bundled("toolagent-v1.pt"))
    out = tmp_path / "m.pt"
    model.save(str(out), temperature=np.float64(0.4), report={"rate": np.float32(0.25), "turns": np.arange(3)})
    again = WorldModel.load(str(out))
    assert again.meta["report"] == {"rate": 0.25, "turns": [0, 1, 2]}
