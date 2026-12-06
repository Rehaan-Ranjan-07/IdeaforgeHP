"""Restormer with per-block GDFN hidden widths (pruned model): the original stays unchanged, slicing is exact, loading is strict.

All three vendored copies of restormer_arch.py are tested, so they cannot drift apart."""
import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

CODE = Path(__file__).resolve().parents[2] / "code"
COPIES = ["high_alt/image_proc/restormer_arch.py",
          "low_alt/third_party/newprep/thermal/restormer_arch.py",
          "low_alt/third_party/final_prep/restormer_arch.py"]


def _load(rel):
    spec = importlib.util.spec_from_file_location("restormer_arch_" + rel.split("/")[0] + str(abs(hash(rel))), CODE / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(params=COPIES, ids=["high_alt", "newprep", "final_prep"])
def A(request):
    return _load(request.param)


def _model(A, hid=None, seed=0):
    torch.manual_seed(seed)
    return A.Restormer(1, 1, hid=hid).double().eval()


def _x():
    torch.manual_seed(1)
    return torch.rand(1, 1, 40, 48, dtype=torch.double)


def _keep_half(A, net):
    """Keep every other hidden neuron of every block."""
    keep = {}
    for s in A.STAGES:
        for i, blk in enumerate(getattr(net, s)):
            hid = blk.ffn.project_out.in_channels
            keep[f"{s}.{i}"] = list(range(0, hid, 2))
    return keep


def test_default_is_the_original_shape(A):
    net = A.Restormer(1, 1)
    assert sum(len(getattr(net, s)) for s in A.STAGES) == 44
    assert net.encoder_level1[0].ffn.project_out.in_channels == 127          # int(48 * 2.66)
    assert net.latent[0].ffn.project_out.in_channels == 1021                 # int(384 * 2.66)
    assert net.refinement[3].ffn.project_out.in_channels == 255              # int(96 * 2.66)


def test_keeping_every_neuron_is_identical(A):
    net = _model(A)
    keep = {f"{s}.{i}": list(range(blk.ffn.project_out.in_channels)) for s in A.STAGES for i, blk in enumerate(getattr(net, s))}
    same = _model(A, hid={b: len(k) for b, k in keep.items()})
    same.load_state_dict(A.slice_state_dict(net.state_dict(), keep))
    x = _x()
    with torch.no_grad():
        assert torch.equal(net(x), same(x))


def test_slicing_equals_zeroing_the_neurons(A):
    net = _model(A)
    keep = _keep_half(A, net)
    zeroed = _model(A)
    zeroed.load_state_dict(net.state_dict())
    for s in A.STAGES:
        for i, blk in enumerate(getattr(zeroed, s)):
            hid = blk.ffn.project_out.in_channels
            drop = [j for j in range(hid) if j not in set(keep[f"{s}.{i}"])]
            blk.ffn.project_out.weight.data[:, drop] = 0
    small = _model(A, hid={b: len(k) for b, k in keep.items()})
    small.load_state_dict(A.slice_state_dict(net.state_dict(), keep))
    x = _x()
    with torch.no_grad():
        full, ablated, sliced = net(x), zeroed(x), small(x)
    assert (full - ablated).abs().max() > 1e-7                               # the test can tell the difference
    assert torch.allclose(ablated, sliced, atol=1e-10, rtol=0)
    assert small.encoder_level1[0].ffn.project_in.out_channels == 2 * 64     # 127 -> 64 kept, two halves


def test_gate_halves_stay_paired(A):
    net = _model(A)
    blk = net.refinement[0].ffn
    hid = blk.project_out.in_channels
    sd = A.slice_state_dict(net.state_dict(), {"refinement.0": [3, 10]})
    w = sd["refinement.0.ffn.project_in.weight"]
    assert w.shape[0] == 4
    orig = net.state_dict()["refinement.0.ffn.project_in.weight"]
    assert torch.equal(w[0], orig[3]) and torch.equal(w[1], orig[10])
    assert torch.equal(w[2], orig[hid + 3]) and torch.equal(w[3], orig[hid + 10])


def test_unknown_block_name_is_rejected(A):
    with pytest.raises(ValueError):
        A.Restormer(1, 1, hid={"refinement.9": 8})
    with pytest.raises(ValueError):
        A.Restormer(1, 1, hid={"nonsense.0": 8})


def _save_pruned(A, tmp_path, embed):
    net = _model(A)
    keep = _keep_half(A, net)
    hid = {b: len(k) for b, k in keep.items()}
    sd = {k: v.float() for k, v in A.slice_state_dict(net.state_dict(), keep).items()}
    path = tmp_path / "pruned.pth"
    if embed:
        torch.save({"params": sd, "hid": hid}, path)
    else:
        torch.save({"params": sd}, path)
        (tmp_path / "pruned.json").write_text(json.dumps({"hid": hid}))
    return path, hid


@pytest.mark.parametrize("embed", [True, False], ids=["hid_in_checkpoint", "hid_in_json"])
def test_loads_pruned_checkpoint_strictly(A, tmp_path, embed):
    path, hid = _save_pruned(A, tmp_path, embed)
    net = A.load_restormer(str(path), weights_only=True)
    path.unlink()                                                             # checkpoints are ~90 MB: do not pile them up in tmp
    assert net.encoder_level1[0].ffn.project_out.in_channels == hid["encoder_level1.0"]
    with torch.no_grad():
        assert net(torch.rand(1, 1, 40, 48)).shape == (1, 1, 40, 48)


def test_pruned_weights_without_widths_fail_loudly(A, tmp_path):
    path, _ = _save_pruned(A, tmp_path, embed=True)
    ck = torch.load(path, weights_only=True)
    path.unlink()
    torch.save({"params": ck["params"]}, tmp_path / "nowidths.pth")           # widths lost
    with pytest.raises(RuntimeError):
        A.load_restormer(str(tmp_path / "nowidths.pth"))
    (tmp_path / "nowidths.pth").unlink()


def test_original_checkpoint_loads_both_formats(A, tmp_path):
    torch.manual_seed(0)
    sd = A.Restormer(1, 1).state_dict()
    torch.save(sd, tmp_path / "plain.pth")
    torch.save({"params": sd}, tmp_path / "wrapped.pth")
    for name in ("plain.pth", "wrapped.pth"):
        net = A.load_restormer(str(tmp_path / name), weights_only=True)
        (tmp_path / name).unlink()
        assert net.refinement[3].ffn.project_out.in_channels == 255
