"""Reference step timings (minutes since the first #@# step) from SIMON segprod recon-all-status.log files, used to
project the wall time of a running job from its live_steps.log. usage: python -I simon_steps.py <status.log>..."""
import re, sys
from datetime import datetime
R = re.compile(r"^#@# (.+?) (\w{3} \w{3} +\d+ [\d:]+ \w+ \d{4})")
for p in sys.argv[1:]:
    st = [(m.group(1), datetime.strptime(" ".join(m.group(2).split()), "%a %b %d %H:%M:%S %Z %Y"))
          for m in map(R.match, open(p, errors="replace")) if m]
    end = [l for l in open(p) if "finished without error" in l or l.startswith("#@#%# recon-all-run-time")]
    t0 = st[0][1]
    print(p.split("/out/")[-1], "; ".join(f"{n} {(t - t0).total_seconds() / 60:.0f}" for n, t in st))
    print("  last lines:", [l.strip()[:90] for l in open(p).readlines()[-2:]])
