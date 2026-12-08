"""E5-merged-attention under FSDP2 (the 4b-encoder run's path): the sharded root's loss and its gathered export."""

import pytest

torch = pytest.importorskip("torch")

from tests.test_merged import DEC, ENC, _tiny


def _batch():
    (ei, em), (di, dm) = ENC, DEC
    labels = di.clone()
    labels[dm == 0] = -100
    labels[:, 0] = -100
    return {"enc_ids": ei, "enc_mask": em, "dec_ids": di, "dec_mask": dm, "labels": labels}


def test_sharded_root_forward_serves_the_merged_model_too():
    from src.train.train import ShardedStitched
    loss, n = ShardedStitched(_tiny())(_batch(), torch.device("cpu"))
    assert n == int((_batch()["labels"] != -100).sum()) and loss.ndim == 0 and torch.isfinite(loss)


def test_merged_load_reties_a_head_missing_from_an_fsdp_export(tmp_path, monkeypatch):
    from src.train import merged
    m = _tiny()
    sd = {k: v for k, v in m.state_dict().items() if k != "lm_head.weight"}
    torch.save(sd, tmp_path / "merged.pt")
    (tmp_path / "merged.json").write_text('{"dec_base": "dec", "enc_base": "enc", "attn": "sdpa"}')
    monkeypatch.setattr(merged.MergedAttention, "from_pretrained", classmethod(lambda cls, *a, **k: _tiny(seed=7)))
    back = merged.MergedAttention.load(tmp_path, gradient_checkpointing=False)
    assert back.lm_head.weight.data_ptr() == back.decoder.embed_tokens.weight.data_ptr()
    (ei, em), (di, dm) = ENC, DEC
    with torch.no_grad():
        torch.testing.assert_close(back(ei, em, di, dm), m(ei, em, di, dm))


def _fsdp_worker(rank: int, world: int, port: int, out: str, q):
    import os

    # CPU only: with a GPU visible, FSDP2's default mesh would move the shards to cuda while the batch stays on the CPU.
    # Set before anything in this spawned process initialises CUDA.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch.distributed as dist
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from torch.distributed.fsdp import FSDPModule

        from src.train.train import shard_stitched
        root = shard_stitched(_tiny().float())
        assert all(type(p).__name__ == "DTensor" for p in root.parameters())  # every parameter is sharded
        # gloo's ReduceOp.AVG is a plain sum, so FSDP2's default reduction (AVG for fp32/bf16, what NCCL runs in
        # training) cannot be checked here: force FSDP's own path instead, a SUM followed by its division by the world
        # size, so a missing or doubled division shows as a factor of two below
        for m in root.modules():
            if isinstance(m, FSDPModule):
                m.set_force_sum_reduction_for_comms(True)
        loss, _ = root(_batch(), torch.device("cpu"))
        loss.backward()
        # the gradients after FSDP's reduce-scatter, gathered: every rank saw the same batch, so they must equal the
        # unsharded model's gradients on that batch (a missing or doubled division by the world size would show here)
        grads = {}
        for n, p in root.named_parameters():
            if p.grad is not None:
                g = p.grad.full_tensor() if type(p.grad).__name__ == "DTensor" else p.grad
                if rank == 0:
                    grads[n.removeprefix("hf.")] = g.detach().float().cpu()
        # the export as train.py gathers it: parameter by parameter, the "hf." prefix removed, rank 0 keeps the copy
        sd = {}
        for n, p in root.named_parameters():
            t = p.full_tensor() if type(p).__name__ == "DTensor" else p
            if rank == 0:
                sd[n.removeprefix("hf.")] = t.detach().to(torch.bfloat16).cpu()
        if rank == 0:
            torch.save(sd, out)
            torch.save(grads, out + ".grads")
            q.put(float(loss.detach()))
    finally:
        dist.destroy_process_group()


def test_fsdp_loss_matches_unsharded_and_the_gathered_export_loads(tmp_path, monkeypatch):
    import socket

    import torch.multiprocessing as mp

    from src.train import merged
    from src.train.train import ShardedStitched
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    out = str(tmp_path / "merged.pt")
    procs = [ctx.Process(target=_fsdp_worker, args=(r, 2, port, out, q)) for r in range(2)]
    try:
        for p in procs:
            p.start()
        for p in procs:
            p.join(120)
        assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
        sharded_loss = q.get(timeout=5)
    finally:  # a hung or failed worker must not outlive the test
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(10)
    ref = _tiny().float()
    ref_loss, _ = ShardedStitched(ref)(_batch(), torch.device("cpu"))
    assert abs(sharded_loss - float(ref_loss.detach())) < 1e-2  # bf16 compute under the mixed-precision policy
    ref_loss.backward()
    grads = torch.load(out + ".grads")
    ref_grads = {n.removeprefix("hf."): p.grad for n, p in ShardedStitched(ref).named_parameters() if p.grad is not None}
    assert grads.keys() == ref_grads.keys() and grads
    g = torch.cat([grads[k].flatten() for k in sorted(grads)])
    r = torch.cat([ref_grads[k].flatten() for k in sorted(grads)])
    # the scale: two ranks saw the same batch, so the reduced gradient is the unsharded one; a missing division by the
    # world size gives 2.0, a doubled one 0.5
    assert 0.95 < float(g.norm() / r.norm()) < 1.05
    for k in sorted(grads):  # and parameter by parameter, so an error confined to one small unit shows too
        if float(ref_grads[k].norm()) == 0:  # a parameter the batch does not reach (e.g. an unused special embedding)
            assert float(grads[k].norm()) == 0, k
        else:
            assert 0.9 < float(grads[k].norm() / ref_grads[k].norm()) < 1.1, k
    assert float(torch.nn.functional.cosine_similarity(g, r, dim=0)) > 0.99  # the direction, through bf16 compute
    (tmp_path / "merged.json").write_text('{"dec_base": "dec", "enc_base": "enc", "attn": "sdpa"}')
    monkeypatch.setattr(merged.MergedAttention, "from_pretrained", classmethod(lambda cls, *a, **k: _tiny(seed=7)))
    back = merged.MergedAttention.load(tmp_path, gradient_checkpointing=False)
    for k, v in ref.state_dict().items():
        torch.testing.assert_close(back.state_dict()[k].float(), v.to(torch.bfloat16).float(), msg=k)
