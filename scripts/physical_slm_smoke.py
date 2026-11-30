"""Bounded GPU smoke test for physical SLM forward + simulated backward."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import threading
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.datasets import SyntheticMicroscopeData
from data.io import expand_config, load_config
from data.preprocessing import generate_bead_templates
from models.wrappers import ParallelEndToEndModel
from physics.hybrid_illumination import compute_illumination_map
from physics.masks import get_initial_phase_mask
from physics.phase_io import quantize_phase
from physics.slm_mailbox import MailboxIlluminationClient, _write_atomic_json, _write_atomic_npy, _sha256_bytes


def _mock_responder(mailbox_dir: Path, stop_event: threading.Event):
    req_dir = mailbox_dir / "requests"
    resp_dir = mailbox_dir / "responses"
    hb_dir = mailbox_dir / "heartbeat"
    seq = 0
    while not stop_event.is_set():
        seq += 1
        _write_atomic_json(
            hb_dir / "slm_worker.json",
            {"protocol_version": 1, "seq": seq, "state": "idle", "updated_utc": "mock"},
        )
        reqs = sorted(p for p in req_dir.iterdir() if p.is_file() and p.suffix == ".json" and not p.name.startswith("."))
        for req_path in reqs:
            req = json.loads(req_path.read_text(encoding="utf-8"))
            req_id = req["request_id"]
            req_path.unlink(missing_ok=True)
            guide = np.load(req_dir / req["sim_guide_file"], allow_pickle=False)
            illum = (guide * 1.25).astype(np.float32)
            illum_file = f"resp_{req_id}_illum.npy"
            _write_atomic_npy(resp_dir / illum_file, illum)
            sha = _sha256_bytes((resp_dir / illum_file).read_bytes())
            _write_atomic_json(
                resp_dir / f"resp_{req_id}.json",
                {"protocol_version": 1, "request_id": req_id, "status": "ok", "illum_file": illum_file, "illum_sha256": sha},
            )
        time.sleep(0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mock-mailbox", action="store_true")
    parser.add_argument("--particles", type=int, default=32)
    args = parser.parse_args()

    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = expand_config(load_config(args.config), str(out_dir))
    cfg["num_particles_range"] = [args.particles, args.particles + 1]
    generate_bead_templates(cfg, str(out_dir))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = ParallelEndToEndModel(cfg)
    mask_param = torch.nn.Parameter(torch.from_numpy(get_initial_phase_mask(cfg)).float().to(device))

    stop_evt = threading.Event()
    responder = None
    if args.mock_mailbox:
        mdir = out_dir / "mock_mailbox"
        cfg["slm_mailbox_dir"] = str(mdir)
        (mdir / "requests").mkdir(parents=True, exist_ok=True)
        (mdir / "responses").mkdir(parents=True, exist_ok=True)
        (mdir / "heartbeat").mkdir(parents=True, exist_ok=True)
        responder = threading.Thread(target=_mock_responder, args=(mdir, stop_evt), daemon=True)
        responder.start()

    try:
        client = MailboxIlluminationClient(cfg["slm_mailbox_dir"], run_id="smoke")
        ds = SyntheticMicroscopeData(1, cfg)
        xyz, target = ds[0]
        xyz_b = xyz.unsqueeze(0).to(device)
        phys_phase = quantize_phase(mask_param, cfg.get("slm_bit_depth", 8))

        w, d = int(cfg["image_volume"][1]), int(cfg["image_volume"][2])
        x_idx = np.arange(w) - w // 2
        z_idx = np.arange(d) - d // 2
        with torch.no_grad():
            sim_guide = compute_illumination_map(
                model.physics.replicas[0], phys_phase.detach(), x_idx, z_idx, chunk_size=cfg.get("slm_asm_chunk_size", 16), checkpoint_chunks=False
            ).cpu().numpy()

        grid = {"sim_px_um": float(cfg["px"]) * 1e6, "num_x": w, "x_origin_index": w // 2, "num_z": d, "z_start_px": -(d // 2)}
        phys_np = client.acquire_illumination(phys_phase.detach().cpu().numpy(), grid, sim_guide=sim_guide)
        illum_leaf = torch.from_numpy(phys_np).to(device=device, dtype=torch.float32).detach().requires_grad_(True)
        out = model(phys_phase, xyz_b, illum_map=illum_leaf)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out, target.unsqueeze(0).to(device).float())
        loss.backward()

        active_x = sorted({int(v) for v in xyz_b[..., 0].reshape(-1).tolist()})
        sim_active = compute_illumination_map(
            model.physics.replicas[0], phys_phase, [x - w // 2 for x in active_x], z_idx, chunk_size=cfg.get("slm_asm_chunk_size", 16), checkpoint_chunks=True
        )
        sim_active.backward(illum_leaf.grad.index_select(0, torch.tensor(active_x, device=device, dtype=torch.long)))
        assert torch.isfinite(mask_param.grad).all() and mask_param.grad.abs().max() > 0
        print(json.dumps({"success": True, "loss": float(loss.item()), "grad_norm": float(mask_param.grad.norm())}))
    finally:
        stop_evt.set()
        if responder is not None:
            responder.join(timeout=2.0)


if __name__ == "__main__":
    main()
