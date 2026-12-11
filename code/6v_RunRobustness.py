#!/usr/bin/env python3
"""6v_RunRobustness.py — run attribution/trigger variants (R buffer, TICI gamma)

Produces:
  topic2_event_table_v2_g15.parquet (R=500, gamma=1.5)
  topic2_event_table_v2_g2.parquet  (R=500, gamma=2.0)
  topic2_event_table_v2_R300.parquet (R=300, gamma=1)
  topic2_event_table_v2_R800.parquet (R=800, gamma=1)
"""
import subprocess, sys

PY = "/Volumes/UIBE-tran/NFIP_tail/venv/bin/python"
INT = "/Volumes/UIBE-tran/NFIP_tail/data/intermediate"
runs = [
    ["500", "1.5", f"{INT}/topic2_event_table_v2_g15.parquet"],
    ["500", "2.0", f"{INT}/topic2_event_table_v2_g2.parquet"],
    ["300", "1.0", f"{INT}/topic2_event_table_v2_R300.parquet"],
    ["800", "1.0", f"{INT}/topic2_event_table_v2_R800.parquet"],
]
for args in runs:
    print(f"=== running 6t R={args[0]} gamma={args[1]} ===")
    r = subprocess.run([PY, "code/6t_TrackAttribution.py"] + args,
                       cwd="/Volumes/UIBE-tran/NFIP_tail", capture_output=True, text=True)
    if r.returncode != 0:
        print("FAILED", r.returncode)
        print(r.stderr[-2000:])
        sys.exit(1)
    print(r.stdout.splitlines()[-4:])
print("ALL ROBUSTNESS RUNS DONE")
