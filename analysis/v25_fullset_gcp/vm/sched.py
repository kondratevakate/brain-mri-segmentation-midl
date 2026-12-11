"""Job scheduler on the VM for the RQ4 full-set run (stdlib only, python3 of Ubuntu 22.04).

Reads /opt/rq4/code/jobs.tsv (job_no, stage, priority, threads, person, case_or_tps, deps) and runs job.sh with a
thread budget of nproc: the ready job with the lowest priority number (then lowest job_no) starts first.
Resumable: a job with /opt/rq4/state/done/<job_no> is skipped; a job whose dependency failed is skipped.

Cost cap: the VM's run time is accumulated in state/runtime_s across reboots (spot preemption + restart). A job is
started only if runtime + its expected wall time (for a base: base + long) stays within BUDGET_H (metadata
rq4-budget-h, re-read every 10 min); otherwise it is deferred. The queue ends when nothing runs and nothing can start. If runtime passes
BUDGET_H + 0.25 h the scheduler stops the running jobs, syncs and powers off (hard stop, independent of
--max-run-duration, which restarts its clock at every start). Expected wall times start from the SIMON segprod logs
and are replaced by the median measured on this VM once a stage has finished jobs.

Progress: sync/progress.log, one line per finished job: [k/N] job stage rc wall peakRAM runtime eta fails skipped.
No case ids in that log (SRPBS ids are restricted); the job_no -> case map is jobs.tsv. Every 10 min: live step
timings of running FreeSurfer jobs (step names and minutes only), host memory, and an rsync of sync/ to the bucket.
At the end: ALL_FINISHED in the log and in the bucket status/, then poweroff.
"""
import os
import re
import statistics
import subprocess
import threading
import time
from datetime import datetime, timezone

R = os.environ.get("RQ4_ROOT", "/opt/rq4")  # override only for the local logic test
ROLE = os.environ["ROLE"]
B = os.environ["B"]
PRICE = float(os.environ["PRICE"])
BUDGET_S = float(os.environ["BUDGET_H"]) * 3600  # re-read from metadata rq4-budget-h every 10 min (see budget())
NSLOTS = os.cpu_count()
SYNC = f"{R}/sync"
P = f"{SYNC}/progress.log"
# Memory reservation per running job, GB (orch 18, 2026-12-11). Measured by docker stats on onh-b/onh-c: FS 8 holds
# 10-11.5 GB during MotionCor (SynthSeg), FS 7.4 cross 0.5-1.2 GB, SAMSEG --threads 4 5.6-11.9 GB (rq4fs-srpbs runlog). Without this, onh-a (n2-96, 384 GB) started 96 FS 8
# jobs at once and the kernel killed all of them (129 rc=1, "Killed"). FS 7.4 base and long are not measured: conservative.
# orch 19 (2026-12-11 09:25Z): fs8 raised 12 -> 22 GB; onh-a (n2-96) measured 20.0-21.0 GB peak, global OOM kills 09:08-09:10Z.
MEM_GB = {"fs8": 22.0, "fs74x": 1.5, "fs74base": 4.0, "fs74long": 2.0, "samseg": 12.0}
MEM_CAP_GB = 0.85 * os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30


def fits_mem(running_stages, stage, cap_gb):
    """True if a job of `stage` can start while jobs of `running_stages` run, under the reservation cap."""
    return sum(MEM_GB[s] for s in running_stages) + MEM_GB[stage] <= cap_gb


EST_H = {"fs8": 4.0, "fs74x": 7.2, "fs74base": 5.7, "fs74long": 3.8, "samseg": 0.17}  # SIMON segprod medians
STEP_RE = re.compile(r"^#@# (.+?) (\w{3} \w{3} +\d+ [\d:]+ \w+ \d{4})")


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ga(key, value):
    """Guest attribute rq4/<key> (readable with get-guest-attributes; needs no storage permission)."""
    subprocess.run(["curl", "-sf", "-X", "PUT", "--data", value[:4000], "-H", "Metadata-Flavor: Google",
                    f"http://metadata.google.internal/computeMetadata/v1/instance/guest-attributes/rq4/{key}"],
                   capture_output=True)


def log(line):
    with open(P, "a") as f:
        f.write(line + "\n")
    subprocess.run(["logger", "-t", "rq4", line], capture_output=True)  # serial console
    ga("last", line)


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).returncode


class Runtime:
    def __init__(self):
        self.path = f"{R}/state/runtime_s"
        self.base = float(open(self.path).read()) if os.path.exists(self.path) else 0.0
        self.t0 = time.time()

    def now(self):
        return self.base + time.time() - self.t0

    def save(self):
        with open(self.path + ".tmp", "w") as f:
            f.write(f"{self.now():.0f}")
        os.replace(self.path + ".tmp", self.path)


def load_jobs():
    jobs = {}
    for line in open(f"{R}/code/jobs.tsv"):
        no, stage, prio, thr, person, what, deps = line.rstrip("\n").split("\t")
        jobs[int(no)] = dict(no=int(no), stage=stage, prio=int(prio), thr=int(thr), person=person, what=what,
                             deps=[] if deps == "-" else [int(d) for d in deps.split(",")])
    return jobs


def live_steps(jobs, running):
    """Step names and minutes since the job start for running FreeSurfer jobs (no ids)."""
    out = []
    for no in sorted(running):
        j = jobs[no]
        if j["stage"] == "samseg":
            continue
        sub = {"fs8": j["what"], "fs74x": j["what"], "fs74base": "base", "fs74long": j["what"] + ".long.base"}[j["stage"]]
        sd = f"{R}/out/fs8" if j["stage"] == "fs8" else f"{R}/out/fs74/{j['person']}"
        st = f"{sd}/{sub}/scripts/recon-all-status.log"
        if not os.path.exists(st):
            continue
        steps = []
        for line in open(st, errors="replace"):
            m = STEP_RE.match(line)
            if m:
                try:
                    t = datetime.strptime(" ".join(m.group(2).split()), "%a %b %d %H:%M:%S %Z %Y")
                except ValueError:
                    continue
                steps.append((m.group(1), t))
        if steps:
            t0 = steps[0][1]
            out.append(f"job {no} {j['stage']} " + "; ".join(f"{n} {(t - t0).total_seconds() / 60:.0f}" for n, t in steps))
    with open(f"{SYNC}/live_steps.log", "w") as f:
        f.write(f"# {utc()} minutes since the first step, per running job\n" + "\n".join(out) + "\n")


def budget():
    """Current run-time budget in seconds: metadata rq4-budget-h if readable, else the start value."""
    global BUDGET_S
    r = subprocess.run(["curl", "-sf", "-H", "Metadata-Flavor: Google",
                        "http://metadata.google.internal/computeMetadata/v1/instance/attributes/rq4-budget-h"],
                       capture_output=True, text=True)
    try:
        new = float(r.stdout) * 3600
    except ValueError:
        return
    if new != BUDGET_S:
        log(f"BUDGET changed {BUDGET_S / 3600:.2f}h -> {new / 3600:.2f}h {utc()}")
        BUDGET_S = new


def sync():
    # needs a storage role for the VM's service account; until then rc != 0 is recorded and the run goes on
    rc = sh(f"gcloud storage rsync -r -q {SYNC} {B}/out >> {R}/state/sync.log 2>&1")
    ga("sync", f"rc={rc} {utc()}")


def main():
    os.makedirs(f"{R}/state/done", exist_ok=True)
    rt = Runtime()
    jobs = load_jobs()
    n = len(jobs)
    done = {no for no in jobs if os.path.exists(f"{R}/state/done/{no}")}
    failed, skipped, running, deferred_logged = set(), set(), {}, set()
    walls = {s: [] for s in EST_H}
    rl = f"{SYNC}/runlog.tsv"
    if os.path.exists(rl):
        for line in open(rl).read().splitlines()[1:]:
            no, stage, rc, wall = line.split("\t")[:4]
            if rc == "0":
                walls[stage].append(float(wall))
    else:
        with open(rl, "w") as f:
            f.write("job_no\tstage\trc\twall_s\tmem_peak_mb\tthreads\tfinished_utc\n")
    k = len(done)
    log(f"QUEUE_START {utc()} role={ROLE} jobs={n} done_before={k} slots={NSLOTS} mem_cap={MEM_CAP_GB:.0f}GB price={PRICE}/h "
        f"budget={BUDGET_S / 3600:.1f}h runtime_before={rt.base / 3600:.2f}h")
    sh(f"echo 'QUEUE_START {utc()} jobs={n} done_before={k}' | gcloud storage cp - {B}/status/QUEUE_START")
    ga("status", f"QUEUE_START {utc()} jobs={n} done_before={k}")
    lock = threading.Lock()

    def est(stage):
        w = walls[stage]
        return statistics.median(w) if w else EST_H[stage] * 3600

    def chain(j):
        return est(j["stage"]) + (est("fs74long") if j["stage"] == "fs74base" else 0)

    def run(j):
        t = time.time()
        rc = subprocess.run(["bash", f"{R}/code/job.sh", str(j["no"]), j["stage"], j["person"], j["what"]]).returncode
        wall = time.time() - t
        mp = f"{R}/state/mempeak/{j['no']}"
        mem = int(open(mp).read().strip()) // 2**20 if os.path.exists(mp) else -1
        with lock:
            running.pop(j["no"], None)
            if rc == 0:
                open(f"{R}/state/done/{j['no']}", "w").close()
                done.add(j["no"])
                walls[j["stage"]].append(wall)
            else:
                failed.add(j["no"])
            with open(rl, "a") as f:
                f.write(f"{j['no']}\t{j['stage']}\t{rc}\t{wall:.0f}\t{mem}\t{j['thr']}\t{utc()}\n")
            nonlocal k
            k += 1
            left = [x for x in jobs.values() if x["no"] not in done | failed | skipped]
            eta = sum(est(x["stage"]) * x["thr"] for x in left) / NSLOTS
            log(f"[{k}/{n}] job={j['no']} {j['stage']} rc={rc} wall={wall:.0f}s peak={mem}MB "
                f"runtime={rt.now() / 3600:.2f}h eta~{eta / 3600:.1f}h fails={len(failed)} skipped={len(skipped)} {utc()}")

    last_sync = 0.0
    hard_stop = False
    while True:
        with lock:
            # skip jobs whose dependency failed or was skipped
            for j in jobs.values():
                if j["no"] in done | failed | skipped or j["no"] in running:
                    continue
                if any(d in failed or d in skipped for d in j["deps"]):
                    skipped.add(j["no"])
                    log(f"SKIP job={j['no']} {j['stage']} reason=dependency {utc()}")
            used = sum(jobs[x]["thr"] for x in running)
            ready = sorted((j for j in jobs.values() if j["no"] not in done | failed | skipped and j["no"] not in running
                            and all(d in done for d in j["deps"])), key=lambda j: (j["prio"], j["no"]))
            launched = 0
            for j in ready:
                if used + j["thr"] > NSLOTS:
                    continue
                if not fits_mem([jobs[x]["stage"] for x in running], j["stage"], MEM_CAP_GB):
                    continue
                if rt.now() + chain(j) > BUDGET_S:
                    # deferred, not dropped: a budget raised in metadata can still start it
                    if j["no"] not in deferred_logged:
                        deferred_logged.add(j["no"])
                        log(f"DEFER job={j['no']} {j['stage']} reason=budget runtime={rt.now() / 3600:.2f}h "
                            f"expected={chain(j) / 3600:.1f}h budget={BUDGET_S / 3600:.1f}h {utc()}")
                    continue
                running[j["no"]] = threading.Thread(target=run, args=(j,), daemon=True)
                running[j["no"]].start()
                used += j["thr"]
                launched += 1
            pending = [j for j in jobs.values() if j["no"] not in done | failed | skipped]
            nrun = len(running)
        if nrun == 0 and launched == 0:
            # nothing runs and nothing can start (all finished, or the rest is over budget / behind a failure)
            for j in pending:
                skipped.add(j["no"])
            break
        if rt.now() > BUDGET_S + 900:
            hard_stop = True
            log(f"HARD_STOP runtime={rt.now() / 3600:.2f}h > budget+0.25h; stopping {nrun} running jobs {utc()}")
            if R == "/opt/rq4":
                sh("docker ps -q | xargs -r docker kill")
            time.sleep(30)
            break
        if time.time() - last_sync > 600:
            rt.save()
            if R == "/opt/rq4":
                budget()
            with lock:
                live_steps(jobs, dict(running))
            sh(f"(date -u +%FT%TZ; free -m | head -2; uptime) >> {SYNC}/host_mem.log")
            with lock:
                per = {}
                for j in jobs.values():
                    st = ("done" if j["no"] in done else "fail" if j["no"] in failed else "skip" if j["no"] in skipped
                          else "run" if j["no"] in running else "wait")
                    per.setdefault(j["stage"], {}).setdefault(st, 0)
                    per[j["stage"]][st] += 1
            mem = subprocess.run(["free", "-m"], capture_output=True, text=True).stdout.split("\n")[1].split()
            ga("summary", f"{utc()} runtime={rt.now() / 3600:.2f}h budget={BUDGET_S / 3600:.1f}h mem_used={mem[2]}MB/"
                          f"{mem[1]}MB " + " ".join(f"{k}:{v}" for k, v in sorted(per.items())))
            ga("live", open(f"{SYNC}/live_steps.log").read())
            ga("runlog_tail", "".join(open(rl).readlines()[-15:]))
            threading.Thread(target=sync, daemon=True).start()
            last_sync = time.time()
        time.sleep(20)
    rt.save()
    msg = (f"ALL_FINISHED {utc()} done={len(done)} failed={len(failed)} skipped={len(skipped)} of {n} "
           f"runtime={rt.now() / 3600:.2f}h hard_stop={hard_stop}")
    log(msg)
    sync()
    sh(f"echo '{msg}' | gcloud storage cp - {B}/status/ALL_FINISHED")
    ga("status", msg)
    open(f"{R}/state/QUEUE_DONE", "w").close()
    time.sleep(30)
    if R == "/opt/rq4":  # never power off a test machine
        sh("poweroff")


if __name__ == "__main__":
    main()
