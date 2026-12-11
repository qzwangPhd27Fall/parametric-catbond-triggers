#!/usr/bin/env python3
"""9w: verify actual page count inside the PDF + file stats"""
import os, re, zlib
p = "/Volumes/UIBE-tran/NFIP_tail/paper/topic2_catbond.pdf"
st = os.stat(p)
print("size:", st.st_size, "mtime:", __import__("datetime").datetime.fromtimestamp(st.st_mtime))
raw = open(p, "rb").read()
counts = re.findall(rb"/Count\s+(\d+)", raw)
print("/Count values found:", [c.decode() for c in counts][:5])
# page objects
pages = len(re.findall(rb"/Type\s*/Page[^s]", raw))
print("/Type /Page objects:", pages)
# try decompressing streams and counting pages in them
total = 0
for m in re.finditer(rb"stream\r?\n(.*?)endstream", raw, re.S):
    try:
        d = zlib.decompress(m.group(1))
        total += len(re.findall(rb"/Type\s*/Page[^s]", d))
    except Exception:
        pass
print("pages inside streams:", total)
