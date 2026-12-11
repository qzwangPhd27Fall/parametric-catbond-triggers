#!/usr/bin/env python3
"""9r6: report trailing chars of every data row in topic2_tables.tex"""
lines = open("/Volumes/UIBE-tran/NFIP_tail/results/tables/topic2_tables.tex", encoding="utf-8").read().split("\n")
for i, ln in enumerate(lines):
    if "&" in ln and "tabular" not in ln and "multicolumn" not in ln and "cmidrule" not in ln:
        tail = ln[-3:].encode("utf-8")
        n_bs = len(ln) - len(ln.rstrip("\\"))
        flag = "OK" if n_bs == 2 else f"<<< BAD ({n_bs} backslashes)"
        print(f"{i+1:3d} bs={n_bs} {flag} | {ln[:60]}")
