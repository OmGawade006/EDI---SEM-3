import http.server
import json
import threading
from pathlib import Path

import numpy as np
import pytest

import reben_finetune as rf

torch = pytest.importorskip("torch")


# ------------------------------------------------------------------------------------------ HTTP resume
class _RangeHandler(http.server.BaseHTTPRequestHandler):
    payload = b""
    cut_after = 0          # first response is truncated after this many bytes (connection dropped)
    calls: list = []

    def log_message(self, *a):  # silence
        pass

    def do_GET(self):  # noqa: N802
        rng = self.headers.get("Range", "bytes=0-")
        start = int(rng.split("=")[1].split("-")[0])
        body = self.payload[start:]
        type(self).calls.append(start)
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{len(self.payload) - 1}/{len(self.payload)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if len(type(self).calls) == 1 and self.cut_after:
            self.wfile.write(body[: self.cut_after])
            self.wfile.flush()
            self.connection.close()
            return
        self.wfile.write(body)


def test_resumable_http_reconnects_with_range():
    payload = np.random.default_rng(0).integers(0, 256, 300_000, dtype=np.uint8).tobytes()
    handler = type("H", (_RangeHandler,), {"payload": payload, "cut_after": 70_000, "calls": []})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        s = rf.ResumableHTTP(f"http://127.0.0.1:{srv.server_address[1]}/f", backoff_base=0.01)
        got = bytearray()
        buf = bytearray(16_384)
        while True:
            n = s.readinto(buf)
            if not n:
                break
            got += buf[:n]
        assert bytes(got) == payload
        assert s.reconnects >= 1 and len(handler.calls) >= 2 and handler.calls[1] > 0   # resumed mid-file
        assert s.total == len(payload)
    finally:
        srv.shutdown()


# --------------------------------------------------------------------------------------- model fidelity
def test_vit_matches_backend_vit():
    from app.models import croma as bc

    cls = rf.build_model_classes()
    torch.manual_seed(0)
    mine = cls["ViT"](64, 2, 12, 16, 8).eval()
    ref = bc.ViT(dim=64, depth=2, in_channels=12).eval()
    assert list(mine.state_dict()) == list(ref.state_dict())
    ref.load_state_dict(mine.state_dict())
    bias = bc.get_2dalibi(16, 225)
    assert torch.allclose(bias, cls["get_2dalibi"](16, 225))
    x = torch.rand(2, 12, 120, 120)
    with torch.no_grad():
        a, b = mine(x, bias), ref(x, bias)
        c = mine(x, bias, n_frozen=1)
    assert torch.allclose(a, b, atol=1e-5), float((a - b).abs().max())
    assert torch.allclose(a, c, atol=1e-6)


def test_base_layout_matches_official_checkpoint_keys():
    """CROMA-base built on the meta device (no memory): same keys and shapes as the backend's vendored official model."""
    from app.models import croma as bc

    with torch.device("meta"):
        mine = rf.build_model_classes()["FTModel"](rf.ARCHS["base"])
        ref = bc.PretrainedCROMA(size="base", modality="unimodal")
    got = rf.official_state.__wrapped__(mine) if hasattr(rf.official_state, "__wrapped__") else {
        "s1_encoder": mine.s1_encoder.state_dict(), "s1_GAP_FFN": mine.GAP_FFN_s1.state_dict(),
        "s2_encoder": mine.s2_encoder.state_dict(), "s2_GAP_FFN": mine.GAP_FFN_s2.state_dict()}
    want = ref.official_state()
    assert set(got) == set(want) - {"joint_encoder"}
    for k in got:
        assert {n: tuple(v.shape) for n, v in got[k].items()} == {n: tuple(v.shape) for n, v in want[k].items()}, k


def test_lora_zero_init_identity_and_merge():
    cls = rf.build_model_classes()
    torch.manual_seed(0)
    m = cls["FTModel"](rf.ARCHS["tiny"]).eval()
    x1, x2 = torch.rand(2, 2, 120, 120), torch.rand(2, 12, 120, 120)
    with torch.no_grad():
        before = m.gap(x1, x2)
    counts = rf.configure_trainable(m, 4, lora_r=4, lora_alpha=8.0)
    assert counts["trainable"] < counts["total"]
    with torch.no_grad():
        same = m.gap(x1, x2)
        assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(before, same))   # B = 0 -> identity
        for n, p in m.named_parameters():
            if n.endswith("lora_B"):
                p.normal_(0, 0.05)
        with_lora = m.gap(x1, x2)
    rf.merge_lora(m)
    assert not any(isinstance(c, cls["LoRALinear"]) for c in m.modules())
    with torch.no_grad():
        merged = m.gap(x1, x2)
    assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(with_lora, merged))
    assert list(m.s1_encoder.state_dict()) == list(cls["ViT"](64, 2, 2).state_dict())   # official key names


def test_unfreeze_blocks_flags():
    m = rf.build_model_classes()["FTModel"](rf.ARCHS["tiny"])
    rf.configure_trainable(m, 1, 0, 0.0)
    assert m.n_frozen == {"s1": 1, "s2": 3}
    assert not m.s2_encoder.transformer.layers[2][0].to_qkv.weight.requires_grad
    assert m.s2_encoder.transformer.layers[3][0].to_qkv.weight.requires_grad
    assert not m.s2_encoder.linear_input.weight.requires_grad and m.proj_s1.net[0].weight.requires_grad


# ------------------------------------------------------------------------------------- loss / metrics
def test_same_location_mask_and_infonce():
    tile = torch.tensor([0, 0, 0, 1])
    i = torch.tensor([5, 6, 8, 5])
    j = torch.tensor([5, 5, 5, 5])
    mk = rf.same_location_mask(tile, i, j)
    assert mk[0, 1] and not mk[0, 2] and not mk[0, 3] and mk.diagonal().all()
    z = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    base = rf.info_nce(z, z, torch.tensor(10.0))
    masked = rf.info_nce(z, z, torch.tensor(10.0), mk)
    assert masked <= base + 1e-6                     # removing negatives can only lower the loss


def test_pair_recall_identity():
    z = torch.randn(20, 8)
    r = rf.pair_recall(z, z)
    assert r["recall@1"] == 1.0 and r["mrr"] == 1.0
    r2 = rf.pair_recall(z, torch.roll(z, 1, 0), ks=(1,))
    assert r2["recall@1"] == 0.0


# --------------------------------------------------------------------- synthetic archive -> shards -> inputs
@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    info = rf.make_synthetic_reben(root, n_train=12, n_val=6, n_test=2)
    return root, info


def test_selection_respects_exclusion(synth):
    import pandas as pd

    root, info = synth
    meta = pd.read_parquet(root / "metadata.parquet")
    assert list(meta.columns)[:6] == ["patch_id", "labels", "split", "country", "s1_name", "s2v1_name"]
    sel, st = rf.select_patches(meta, set(info["excluded"]), 100, 100, seed=1)
    assert not set(sel.patch_id) & set(info["excluded"])
    assert st["n_excluded_leakage_in_pool"] == 3 and (sel.split == "train").sum() == 12 - 3
    assert (sel.split == "val").sum() == 6 and set(sel.split) == {"train", "val"}   # 'test' never selected


def test_extract_fills_shards_resumes_and_flags_incomplete(synth, tmp_path):
    import pandas as pd

    root, info = synth
    meta = pd.read_parquet(root / "metadata.parquet")
    sel, _ = rf.select_patches(meta, set(), 100, 100, seed=1)
    store = rf.ShardStore(tmp_path / "sh", len(sel))
    states = rf.extract_all({"s1": str(root / rf.FILES["s1"]), "s2": str(root / rf.FILES["s2"])}, store, sel, 0, 1000.0)
    broken_row = int(np.flatnonzero(sel.patch_id == info["broken_patch"])[0]) if (sel.patch_id == info["broken_patch"]).any() else None
    assert states["s2"]["found"] == len(sel) and states["s2"]["bad"] == 0
    assert states["s1"]["found"] == len(sel) - (1 if broken_row is not None else 0)
    if broken_row is not None:
        assert not store.ok["s1"][broken_row] and not store.valid()[broken_row]
    # content check on one patch: native S2 10 m band B02 equals what was written into the tar
    import io, tarfile, tifffile, zstandard

    pid = sel.patch_id[0]
    with open(root / rf.FILES["s2"], "rb") as fh, zstandard.ZstdDecompressor().stream_reader(fh) as sr, tarfile.open(fileobj=sr, mode="r|") as tf:
        for m in tf:
            if m.name.endswith(f"{pid}_B02.tif"):
                ref = tifffile.imread(io.BytesIO(tf.extractfile(m).read()))
                break
    assert np.array_equal(store.arr["s2_10"][0, 0], ref)
    # second pass is a no-op (resume): reads nothing
    again = rf.extract_all({"s1": str(root / rf.FILES["s1"]), "s2": str(root / rf.FILES["s2"])}, store, sel, 0, 1000.0)
    assert again["s2"]["found"] == 0 and again["s2"]["need"] == 0
    store.close()


def test_to_croma_inputs_matches_numpy_reference(synth, tmp_path):
    """GPU-side upsample/reorder/normalise (run here on CPU) == the backend's numpy preprocessing (bilinear_resize + normalise)."""
    import pandas as pd

    from app.models import croma as bc
    from app.preprocessing.sentinel2 import bilinear_resize

    root, _ = synth
    meta = pd.read_parquet(root / "metadata.parquet")
    sel, _ = rf.select_patches(meta, set(), 100, 100, seed=1)
    store = rf.ShardStore(tmp_path / "sh2", len(sel))
    rf.extract_all({"s1": str(root / rf.FILES["s1"]), "s2": str(root / rf.FILES["s2"])}, store, sel, 0, 1000.0)
    store.close()
    ds = rf.BatchDataset(tmp_path / "sh2", len(sel), [np.array([0, 1])], {"tile": np.zeros(len(sel), np.int32), "i": np.zeros(len(sel), np.int32),
                                                                      "j": np.zeros(len(sel), np.int32), "y": np.zeros((len(sel), 19), np.uint8)})
    b = ds[0]
    mean2, std2 = np.linspace(800, 2000, 12), np.linspace(300, 900, 12)
    mean1, std1 = np.array([-15.0, -22.0]), np.array([5.0, 6.0])
    stats = {"s1": {"mean": mean1, "std": std1}, "s2": {"mean": mean2, "std": std2}}
    s1, s2 = rf.to_croma_inputs(b, stats, torch.device("cpu"), aug=False)
    arrs = {g: np.load(tmp_path / "sh2" / f"{g}.npy") for g in rf.S2_GROUPS}
    ref = np.zeros((2, 12, 120, 120), np.float32)
    for k, band in enumerate(rf.CROMA_S2_BANDS):
        for g, (bands, size) in rf.S2_GROUPS.items():
            if band in bands:
                for n in range(2):
                    ref[n, k] = bilinear_resize(arrs[g][n, bands.index(band)], 120, 120)
    ref_t = bc.preprocess_s2(ref, mean2, std2)
    assert torch.allclose(s2, ref_t, atol=1e-5)
    from app.preprocessing.sentinel1 import CLIP_RANGE_DB

    raw1 = np.load(tmp_path / "sh2" / "s1.npy")[:2].astype(np.float32)
    for c, pol in enumerate(("VV", "VH")):  # the backend caches clipped dB, so the reference is clipped too
        lo, hi = CLIP_RANGE_DB[pol]
        raw1[:, c] = np.clip(np.nan_to_num(raw1[:, c], nan=lo, posinf=hi, neginf=lo), lo, hi)
    ref1 = bc.preprocess_s1(raw1, mean1, std1)
    assert torch.allclose(s1, ref1, atol=1e-5)
    s1a, s2a = rf.to_croma_inputs(b, stats, torch.device("cpu"), aug=True, gen=np.random.default_rng(3))
    assert s1a.shape == s1.shape and s2a.shape == s2.shape


# ----------------------------------------------------------------------------------- end-to-end dry run
def test_dry_run_end_to_end_and_resume(tmp_path):
    base = ["--dry-run", "--work-dir", str(tmp_path / "w"), "--scratch-dir", str(tmp_path / "s"),
            "--subset-train", "24", "--subset-val", "12", "--epochs", "2", "--batch-size", "8", "--log-every", "1000"]
    r1 = rf.run(base + ["--time-budget-hours", "1e-12"])      # stops after the first optimiser step with a checkpoint
    # budget covers the whole run; export is attempted when stopped for time, but no epoch finished -> nothing exported
    assert r1["train"]["stopped_for_time"] and r1.get("export") is None
    assert (tmp_path / "w" / "ckpt" / "ckpt_last.pt").is_file()
    r2 = rf.run(base + ["--resume"])
    assert r2["train"]["resumed"] and r2["train"]["state"]["epoch"] == 2
    out = Path(r2["export"])
    assert out.is_file() and out.stat().st_size < 1e9
    rows = [json.loads(l) for l in (tmp_path / "w" / "metrics.jsonl").read_text().splitlines()]
    val_epochs = [r["epoch"] for r in rows if r["type"] == "val"]
    assert val_epochs == [0, 1, 2]
    ck = torch.load(out, map_location="cpu", weights_only=True)
    assert set(ck) == {"s1_encoder", "s1_GAP_FFN", "s2_encoder", "s2_GAP_FFN"}
    meta = json.loads(Path(str(out) + ".json").read_text())
    assert meta["leakage_guard"]["exclusion_sha256"] and meta["norm_stats"]["modalities"]["s2"]["mean"]
    sel = json.loads((tmp_path / "w" / "selection_stats.json").read_text())
    assert sel["n_excluded_leakage_in_pool"] == 3
    # leakage guard is mandatory outside dry-run
    with pytest.raises(SystemExit):
        rf.run(["--work-dir", str(tmp_path / "w2"), "--scratch-dir", str(tmp_path / "s2"), "--source-dir", str(tmp_path / "s" / "synthetic_reben"),
                "--stages", "prepare"])
