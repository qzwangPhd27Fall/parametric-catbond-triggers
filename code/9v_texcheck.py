#!/usr/bin/env python3
"""9v: word/byte stats of topic2 tex + check for truncation markers"""
t = open("/Volumes/UIBE-tran/NFIP_tail/paper/topic2_catbond.tex", encoding="utf-8").read()
print("bytes:", len(t))
print("words:", len(t.split()))
print("has end{document}:", t.rstrip().endswith("\\end{document}"))
print("has appendix:", "\\appendix" in t)
print("has Proposition:", "begin{proposition}" in t)
print("has 4 figures:", [f"fig_t2_{i}" in t for i in (1, 2, 3, 4)])
print("has input tables:", "topic2_tables" in t)
# section titles
import re
for m in re.findall(r"\\section\{([^}]*)\}", t):
    print("  section:", m[:60])
