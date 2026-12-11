#!/usr/bin/env bash
# Run one job of the RQ4 full-set plan. usage: job.sh <job_no> <stage> <person> <case_or_tps>
# Commands and flags are those of the SIMON segprod run (recon-all.log headers, 2026-12-03):
#   fs8      freesurfer/freesurfer:8.0.0  recon-all -all -s <case> -i <T1w> -threads 1
#   fs74x    freesurfer/freesurfer:7.4.1  recon-all -all -s <case> -i <T1w> -threads 1
#   fs74base freesurfer/freesurfer:7.4.1  recon-all -base base -tp <case> ... -all -openmp 2
#   fs74long freesurfer/freesurfer:7.4.1  recon-all -long <case> base -all -threads 1
#   samseg   freesurfer/freesurfer:8.0.0  run_samseg -i <T1w> -o <dir> --threads 4   (as the ON-H run of orch 15)
# FS 7.4 subjects live per person in $R/out/fs74/<person> (SUBJECTS_DIR), so base is named "base" as on SIMON.
# A partial subject dir of an interrupted run (spot preemption) is removed before the rerun.
# The container's cgroup memory.peak is recorded as the job's peak RAM. Exit code = the tool's exit code.
# On rc 0: small outputs (stats, scripts, aseg.mgz, aparc+aseg.mgz; SAMSEG seg.mgz + stats) are copied to
# $R/sync/<stage>/... for the bucket; full outputs stay on the VM disk. On failure: recon-all.log goes to $R/sync/failed/.
set -uo pipefail
R=/opt/rq4
no=$1; stage=$2; person=$3; what=$4
lic=(-v "$R/license.txt:/lic.txt:ro" -e FS_LICENSE=/lic.txt)
case $stage in
  fs8)      img=freesurfer/freesurfer:8.0.0; SD=$R/out/fs8; sub=$what
            cmd="recon-all -all -s $what -i /in/$what.nii.gz -threads 1" ;;
  fs74x)    img=freesurfer/freesurfer:7.4.1; SD=$R/out/fs74/$person; sub=$what
            cmd="recon-all -all -s $what -i /in/$what.nii.gz -threads 1" ;;
  fs74base) img=freesurfer/freesurfer:7.4.1; SD=$R/out/fs74/$person; sub=base
            cmd="recon-all -base base -tp ${what//,/ -tp } -all -openmp 2" ;;
  fs74long) img=freesurfer/freesurfer:7.4.1; SD=$R/out/fs74/$person; sub=$what.long.base
            cmd="recon-all -long $what base -all -threads 1" ;;
  samseg)   img=freesurfer/freesurfer:8.0.0; SD=$R/out/samseg/$what; sub=work
            cmd="run_samseg -i /in/$what.nii.gz -o /subj/work --threads 4" ;;
  *) echo "unknown stage $stage" >&2; exit 2 ;;
esac
mkdir -p "$SD"; rm -rf "${SD:?}/$sub" "$SD/.mempeak_$no"
docker rm -f "j$no" >/dev/null 2>&1
docker run --rm --name "j$no" -v "$R/in:/in:ro" -v "$SD:/subj" "${lic[@]}" -e SUBJECTS_DIR=/subj "$img" \
  bash -c "$cmd > /subj/.stdout_$no 2>&1; rc=\$?; cat /sys/fs/cgroup/memory.peak > /subj/.mempeak_$no 2>/dev/null; exit \$rc"
rc=$?
mkdir -p "$R/state/mempeak"; mv -f "$SD/.mempeak_$no" "$R/state/mempeak/$no" 2>/dev/null
O=$R/sync/$stage
if [ "$stage" = samseg ]; then
  if [ "$rc" -eq 0 ]; then
    mkdir -p "$O/$what"
    for f in seg.mgz samseg.stats sbtiv.stats samseg.fs.stats; do
      if [ -f "$SD/work/$f" ]; then cp "$SD/work/$f" "$O/$what/"; else rc=3; fi
    done
    [ "$rc" -eq 0 ] && rm -rf "$SD/work"
  fi
else
  rel=$sub; [ "$stage" = fs8 ] || rel=$person/$sub
  if [ "$rc" -eq 0 ]; then
    mkdir -p "$O/$rel/mri"
    cp -r "$SD/$sub/stats" "$SD/$sub/scripts" "$O/$rel/"
    cp "$SD/$sub/mri/aseg.mgz" "$SD/$sub/mri/aparc+aseg.mgz" "$O/$rel/mri/" || rc=3
  else
    mkdir -p "$R/sync/failed/$stage/$rel"; cp "$SD/$sub/scripts/recon-all.log" "$R/sync/failed/$stage/$rel/" 2>/dev/null
  fi
fi
mv -f "$SD/.stdout_$no" "$R/state/stdout_$no.log" 2>/dev/null
exit "$rc"
