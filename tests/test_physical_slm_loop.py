import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physics.slm_mailbox import MailboxIlluminationClient, _sha256_bytes, _write_atomic_json, _write_atomic_npy


def test_mailbox_client_caching_and_waiting_approval_heartbeat():
    with tempfile.TemporaryDirectory() as tmp:
        mdir = Path(tmp)
        client = MailboxIlluminationClient(mdir, run_id="t1", acquire_timeout_s=0.3, heartbeat_stale_s=2.0, poll_interval_s=0.02)
        phase = np.zeros((32, 32), dtype=np.float32)
        guide = np.ones((16, 8), dtype=np.float32)
        grid = {"sim_px_um": 1.0, "num_x": 16, "x_origin_index": 8, "num_z": 8, "z_start_px": -4}

        def responder():
            req_dir = mdir / "requests"
            resp_dir = mdir / "responses"
            hb_dir = mdir / "heartbeat"
            while not list(req_dir.glob("req_*.json")):
                time.sleep(0.01)
            req_path = list(req_dir.glob("req_*.json"))[0]
            req = json.loads(req_path.read_text(encoding="utf-8"))
            req_id = req["request_id"]
            # Simulate waiting_approval longer than acquire_timeout_s
            for seq in range(1, 6):
                _write_atomic_json(hb_dir / "slm_worker.json", {"seq": seq, "state": "waiting_approval"})
                time.sleep(0.08)
            illum = (guide * 2.0).astype(np.float32)
            ifile = f"resp_{req_id}_illum.npy"
            _write_atomic_npy(resp_dir / ifile, illum)
            sha = _sha256_bytes((resp_dir / ifile).read_bytes())
            _write_atomic_json(resp_dir / f"resp_{req_id}.json", {"status": "ok", "request_id": req_id, "illum_file": ifile, "illum_sha256": sha})

        t = threading.Thread(target=responder, daemon=True)
        t.start()
        out1 = client.acquire_illumination(phase, grid, sim_guide=guide)
        t.join(timeout=2.0)
        np.testing.assert_allclose(out1, guide * 2.0)

        # Second call with identical phase hits cache without new request
        out2 = client.acquire_illumination(phase, grid, sim_guide=guide)
        np.testing.assert_allclose(out2, out1)
