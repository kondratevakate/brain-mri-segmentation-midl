#!/usr/bin/env bash
# Smoke: the first case with all 5 tools, 4 jobs at once x 4 threads (the production load), timed by job.sh.
R=/opt/rq4; c=$(head -1 "$R/code/cases.tsv" | cut -d' ' -f1)
echo "SMOKE_START $c $(date -u +%FT%TZ)"
printf "%s\n" samseg synthseg tigerbx brainchop_mindmap brainchop_mindsnap | \
  xargs -P 4 -I{} bash -c "bash $R/code/job.sh {} $c; echo \"smoke {} rc=\$?\""
for t in samseg synthseg tigerbx brainchop_mindmap brainchop_mindsnap; do tail -n +2 "$R/out/$t/runlog.tsv" | sed "s/^/$t /"; done
echo "SMOKE_END $(date -u +%FT%TZ)"
