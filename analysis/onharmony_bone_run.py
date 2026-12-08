"""Run simon_bone_vs_brain.py over all ON-Harmony people in parallel parts, with progress logs.

One run per person (reference = that person's NOT1ACH001 session) into <out_root>/<person>/;
<out_root>/part<i>.log gets the per-scan lines, a global counter with ETA and every exit code.
The out_root must not exist yet.

Usage: python -I onharmony_bone_run.py <fastsurfer_out_dir> <avatar_src_dir> <out_root> <n_parts> <itk_threads> <fitter_script>

<fitter_script> is a file name next to this one (simon_bone_vs_brain.py or simon_bone_noposterior.py).
"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REFERENCE_SESSION = "ses-NOT1ACH001"
HERE = Path(__file__).resolve().parent


def plan(files_dir):
    people = {}
    for p in sorted(Path(files_dir).iterdir()):
        if p.is_dir():
            people.setdefault(p.name.split("_")[0], []).append(p.name)
    jobs = []
    for person, keys in people.items():
        ref = f"{person}_{REFERENCE_SESSION}"
        if ref not in keys:
            raise SystemExit(f"{person}: reference {ref} is missing")
        jobs.append((person, ref, [k for k in keys if k != ref]))
    return jobs


def run_part(i, jobs, files_dir, avatar_src, out_root, env, failures, fitter):
    total, done, start = sum(len(j[2]) for j in jobs), 0, time.time()
    with open(out_root / f"part{i}.log", "a", encoding="utf-8") as log:
        for person, ref, keys in jobs:
            cmd = [sys.executable, "-I", "-u", str(fitter), files_dir, avatar_src, str(out_root / person), "yes", ref, *keys]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
            for line in proc.stdout:
                log.write(line)
                if f" {person}_" in line and " scale " in line:
                    done += 1
                    eta = (time.time() - start) / done * (total - done) / 60
                    log.write(f"[part{i}] {done}/{total} done, ETA {eta:.0f} min, {time.strftime('%H:%M')}\n")
                log.flush()
            code = proc.wait()
            log.write(f"[part{i}] {person} exit code {code}\n")
            log.flush()
            if code != 0:
                failures.append((person, code))
        log.write(f"[part{i}] FINISHED {done}/{total}\n")


def main(files_dir, avatar_src, out_root, n_parts, itk_threads, fitter_name):
    fitter = HERE / fitter_name
    if not fitter.is_file():
        raise SystemExit(f"no fitter script {fitter}")
    out_root, n_parts = Path(out_root), int(n_parts)
    jobs = plan(files_dir)
    out_root.mkdir(parents=True, exist_ok=False)
    parts = [[] for _ in range(n_parts)]
    for job in sorted(jobs, key=lambda j: -len(j[2])):   # longest first, into the lightest part
        min(parts, key=lambda p: sum(len(j[2]) for j in p)).append(job)
    env = dict(os.environ, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=str(int(itk_threads)))
    print(f"{len(jobs)} people, {sum(len(j[2]) for j in jobs)} fits, parts: {[sum(len(j[2]) for j in p) for p in parts]}", flush=True)
    failures = []
    threads = [threading.Thread(target=run_part, args=(i, p, files_dir, avatar_src, out_root, env, failures, fitter))
               for i, p in enumerate(parts)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"all parts finished; failed runs: {failures}", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    if len(sys.argv) != 7:
        sys.exit(__doc__)
    main(*sys.argv[1:])
