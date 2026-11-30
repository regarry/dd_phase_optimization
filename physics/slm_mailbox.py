"""Shared-drive mailbox client for physical SLM forward propagation."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np


def _utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_atomic_bytes(path: Path, data: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{uuid.uuid4().hex}_{path.name}")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _write_atomic_json(path: Path, payload: dict):
    _write_atomic_bytes(path, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def _write_atomic_npy(path: Path, array: np.ndarray):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{uuid.uuid4().hex}_{path.name}")
    with open(tmp, "wb") as handle:
        np.save(handle, np.asarray(array), allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


class MailboxIlluminationClient:
    """Sends quantized phase + sim_guide to SLM PC and receives physical I(x, z)."""

    def __init__(
        self,
        mailbox_dir,
        *,
        run_id=None,
        acquire_timeout_s=300.0,
        heartbeat_stale_s=60.0,
        poll_interval_s=0.1,
        cache_by_phase_hash=True,
    ):
        self.root = Path(mailbox_dir)
        self.req_dir = self.root / "requests"
        self.resp_dir = self.root / "responses"
        self.hb_dir = self.root / "heartbeat"
        for d in (self.req_dir, self.resp_dir, self.hb_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.run_id = run_id or uuid.uuid4().hex[:8]
        self.acquire_timeout_s = float(acquire_timeout_s)
        self.heartbeat_stale_s = float(heartbeat_stale_s)
        self.poll_interval_s = float(poll_interval_s)
        self.cache_by_phase_hash = bool(cache_by_phase_hash)
        self._seq = 0
        self._cache = {}
        self.reference_scale = 1.0
        self.last_response = None

    def write_heartbeat(self, state="running", epoch=0, step=0):
        _write_atomic_json(
            self.hb_dir / "gpu_trainer.json",
            {
                "protocol_version": 1,
                "run_id": self.run_id,
                "state": state,
                "epoch": int(epoch),
                "step": int(step),
                "updated_utc": _utc_now_iso(),
            },
        )

    def _read_worker_heartbeat(self):
        hb_path = self.hb_dir / "slm_worker.json"
        if not hb_path.exists():
            return None
        try:
            return json.loads(hb_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def acquire_illumination(
        self,
        phase_rad: np.ndarray,
        grid: dict,
        *,
        sim_guide: np.ndarray = None,
        training_status: dict = None,
        mode: str = "acquire",
        bit_depth: int = 8,
        apply_reference_scale: bool = True,
    ):
        phase_arr = np.ascontiguousarray(phase_rad, dtype=np.float32)
        phase_bytes = phase_arr.tobytes()
        phase_sha = _sha256_bytes(phase_bytes)

        if mode == "acquire" and self.cache_by_phase_hash and phase_sha in self._cache:
            cached = self._cache[phase_sha]
            return (cached * self.reference_scale) if apply_reference_scale else cached

        self._seq += 1
        req_id = f"{self._seq:08d}_{self.run_id}_{uuid.uuid4().hex[:6]}"
        phase_file = f"req_{req_id}_phase.npy"
        _write_atomic_npy(self.req_dir / phase_file, phase_arr)
        file_phase_sha = _sha256_bytes((self.req_dir / phase_file).read_bytes())

        guide_file = None
        guide_sha = None
        if sim_guide is not None:
            guide_arr = np.ascontiguousarray(sim_guide, dtype=np.float32)
            guide_file = f"req_{req_id}_sim_guide.npy"
            _write_atomic_npy(self.req_dir / guide_file, guide_arr)
            guide_sha = _sha256_bytes((self.req_dir / guide_file).read_bytes())

        req_payload = {
            "protocol_version": 1,
            "request_id": req_id,
            "run_id": self.run_id,
            "epoch": int((training_status or {}).get("epoch", 0)),
            "step": int((training_status or {}).get("step", 0)),
            "mode": mode,
            "phase_file": phase_file,
            "phase_sha256": file_phase_sha,
            "phase_shape": list(phase_arr.shape),
            "slm_bit_depth": int(bit_depth),
            "sim_guide_file": guide_file,
            "sim_guide_sha256": guide_sha,
            "grid": grid,
            "training_status": training_status or {},
        }
        _write_atomic_json(self.req_dir / f"req_{req_id}.json", req_payload)

        resp_json = self.resp_dir / f"resp_{req_id}.json"
        start = time.monotonic()
        last_hb_seq = None
        last_hb_seen = start

        while not resp_json.exists():
            now = time.monotonic()
            hb = self._read_worker_heartbeat()
            if hb is not None:
                if hb.get("seq") != last_hb_seq:
                    last_hb_seq = hb.get("seq")
                    last_hb_seen = now
                if hb.get("state") == "error":
                    raise RuntimeError(f"SLM worker reported error: {hb.get('error')}")
                active_waiting = hb.get("state") in (
                    "waiting_approval",
                    "autofocusing",
                    "capturing",
                    "standby_powered_off",
                )
                if active_waiting and (now - last_hb_seen) <= self.heartbeat_stale_s:
                    time.sleep(self.poll_interval_s)
                    continue

            if now - start > self.acquire_timeout_s:
                raise TimeoutError(
                    f"Timed out waiting for SLM response {req_id} after {self.acquire_timeout_s}s"
                )
            time.sleep(self.poll_interval_s)

        resp = json.loads(resp_json.read_text(encoding="utf-8"))
        if resp.get("status") != "ok":
            raise RuntimeError(f"SLM worker failed request {req_id}: {resp.get('error')}")

        illum_path = self.resp_dir / resp["illum_file"]
        illum_bytes = illum_path.read_bytes()
        if _sha256_bytes(illum_bytes) != resp["illum_sha256"]:
            raise ValueError(f"Response SHA-256 mismatch for {req_id}")
        illum_raw = np.load(illum_path, allow_pickle=False).astype(np.float32)
        self.last_response = resp

        if mode == "acquire" and self.cache_by_phase_hash:
            self._cache = {phase_sha: illum_raw}

        return (illum_raw * self.reference_scale) if apply_reference_scale else illum_raw

    def calibrate_reference_scale(self, phase_rad: np.ndarray, sim_ref: np.ndarray, grid: dict, bit_depth: int = 8):
        """Calibrate scalar c_cal = sum(I_sim_ref) / sum(I_phys_ref) once at run start."""
        phys_ref = self.acquire_illumination(
            phase_rad,
            grid,
            sim_guide=sim_ref,
            mode="calibrate_reference",
            bit_depth=bit_depth,
            apply_reference_scale=False,
        )
        phys_sum = float(np.sum(phys_ref, dtype=np.float64))
        sim_sum = float(np.sum(sim_ref, dtype=np.float64))
        if phys_sum <= 0 or sim_sum <= 0:
            raise ValueError(f"Reference calibration requires positive sums (phys={phys_sum}, sim={sim_sum})")
        self.reference_scale = sim_sum / phys_sum
        return {
            "reference_scale": float(self.reference_scale),
            "phys_sum": phys_sum,
            "sim_sum": sim_sum,
        }
