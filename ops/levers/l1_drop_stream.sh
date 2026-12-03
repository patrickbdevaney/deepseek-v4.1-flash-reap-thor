#!/usr/bin/env bash
# Tick 98: free the lever-1 teacher replay stream (~2 GiB h.npy) once the GPTQ overlay is built.
# finish (l1_gptq_overlay.py cmd_finish) reads only report/ + overlay files; ledger.json is kept for resumability.
set -u
W=/home/patrickd/models/v41-work; LOG=/home/patrickd/deepseek-v4.1-flash-reap-thor/ops/logs/lever1.log
T=$W/lever1/run/teacher; N0=$(wc -l < $LOG)   # ignore STOPs from earlier attempts
until tail -n +$((N0+1)) $LOG | grep -q "overlay built; A/B"; do
  tail -n +$((N0+1)) $LOG | grep -q "\[lever1\].*STOP" && { echo "[l1-drop] lever1 STOPPED; leaving stream" >> $LOG; exit 0; }
  sleep 60
done
rm -f $T/h.npy $T/pre_mix.npy
echo "[l1-drop] $(date -Is) dropped teacher stream h.npy/pre_mix.npy ($(df -h /home | awk 'NR==2{print $4}') free)" >> $LOG
