"""Regression test for the RQ4 full-set scheduler memory admission (2026-12-11).

onh-a (n2-standard-96, 384 GB) started 96 FreeSurfer 8 jobs at once; each holds 10-11.5 GB during MotionCor, so the
kernel killed all of them. The scheduler must not admit a job whose memory reservation would exceed the cap.
"""
import importlib.util
import os
from pathlib import Path

import pytest

SCHED = Path(__file__).resolve().parents[1] / "analysis" / "v25_fullset_gcp" / "vm" / "sched.py"


@pytest.fixture(scope="module")
def sched():
    if not SCHED.exists():
        pytest.skip("v25 scheduler not present")
    stub = not hasattr(os, "sysconf")  # Windows: sched.py targets Linux; a 64 GB stub lets the module import
    if stub:
        os.sysconf = lambda name: {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 64 * 2**30 // 4096}[name]
    env = {"ROLE": "test", "B": "gs://none", "PRICE": "0", "BUDGET_H": "1"}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        spec = importlib.util.spec_from_file_location("sched_v25", SCHED)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if stub:
            del os.sysconf
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    return mod


def test_ninety_six_fs8_do_not_fit_in_384_gb(sched):
    cap = 0.85 * 384
    running = []
    while sched.fits_mem(running, "fs8", cap):
        running.append("fs8")
    assert len(running) == 14  # 14 * 22 GB = 308 GB <= 326.4 GB; 96 would need 2112 GB


def test_small_jobs_still_fill_free_memory(sched):
    cap = 0.85 * 64
    running = ["fs8"] * 2  # 44 GB reserved on onh-b (c2d-standard-16)
    assert not sched.fits_mem(running, "fs8", cap)
    assert sched.fits_mem(running, "fs74x", cap)


def test_every_stage_has_a_reservation(sched):
    assert set(sched.EST_H) <= set(sched.MEM_GB)


def test_fs8_reservation_covers_measured_peak(sched):
    # onh-a (n2-96) 2026-12-11 09:08-09:10Z: FS 8 peaked at 20.0-21.0 GB and global OOM killed 27 of 27 jobs.
    assert sched.MEM_GB["fs8"] >= 21.0
