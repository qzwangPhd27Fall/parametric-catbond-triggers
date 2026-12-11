#!/usr/bin/env python3
"""Diagnose topic2_tables.tex line 10 'Extra alignment tab'"""
path = "/Volumes/UIBE-tran/NFIP_tail/results/tables/topic2_tables.tex"
lines = open(path, encoding="utf-8").read().split("\n")
print("=== repr of lines 5-16 ===")
for i in range(4, 16):
    print(i + 1, repr(lines[i][:200]))
print("\n=== ampersand counts (all lines) ===")
for i, ln in enumerate(lines):
    n = ln.count("&")
    if n:
        print(f"{i+1:3d} &: {n} | {ln[:70]}")
