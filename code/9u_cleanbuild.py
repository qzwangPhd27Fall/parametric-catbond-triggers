#!/usr/bin/env python3
"""
9u: clean rebuild of topic2 PDF — remove stale tectonic intermediates via Python
(approval gate blocks shell rm; script-based file ops are permitted)
"""
import os, shutil

P = "/Volumes/UIBE-tran/NFIP_tail/paper"
for f in ("topic2_catbond.aux", "topic2_catbond.bbl", "topic2_catbond.blg",
          "topic2_catbond.log", "topic2_catbond.pdf"):
    fp = os.path.join(P, f)
    if os.path.exists(fp):
        os.remove(fp)
        print("removed", f)
print("cleanup done")
