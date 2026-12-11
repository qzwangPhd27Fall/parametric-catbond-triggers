#!/usr/bin/env python3
"""6y_verify2.py — verify topic2 v2 PDF page count + citation integrity"""
import re, subprocess

PDF = "/Volumes/UIBE-tran/NFIP_tail/paper/topic2_catbond.pdf"
data = open(PDF, "rb").read()
# count /Type /Page objects (not /Pages)
pages = len(re.findall(rb"/Type\s*/Page[^s]", data))
print("pages:", pages)
print("size KB:", len(data) // 1024)

# compile log check: undefined citations
r = subprocess.run(
    ["/opt/anaconda3/bin/tectonic", "--print", "--keep-logs", "topic2_catbond.tex"],
    cwd="/Volumes/UIBE-tran/NFIP_tail/paper", capture_output=True, text=True, timeout=300)
log = r.stdout + r.stderr
undef = re.findall(r"Warning: (?:Citation|Reference) `([^']+)' undefined", log)
print("undefined:", len(undef), sorted(set(undef))[:10])
over = re.findall(r"Overfull \\hbox", log)
print("overfull hbox:", len(over))
