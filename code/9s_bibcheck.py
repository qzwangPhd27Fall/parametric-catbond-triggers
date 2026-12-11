#!/usr/bin/env python3
"""9s: validate refs.bib — brace balance, & outside braces, entry count"""
import re
txt = open("/Volumes/UIBE-tran/NFIP_tail/paper/refs.bib", encoding="utf-8").read()
entries = re.findall(r"@(\w+)\{([^,]+),", txt)
print(f"entries: {len(entries)}")
# split entries
parts = re.split(r"(?=@\w+\{)", txt)
bad = []
for p in parts:
    if not p.startswith("@"):
        continue
    key = re.match(r"@\w+\{([^,]+),", p)
    k = key.group(1) if key else "?"
    depth = 0
    for ch in p:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
    if depth != 0:
        bad.append((k, "brace imbalance", depth))
    # & outside braces
    for m in re.finditer(r"&", p):
        before = p[:m.start()]
        if before.count("{") <= before.count("}"):
            bad.append((k, "& outside braces", ""))
            break
print("problem entries:", bad if bad else "none")
# duplicate keys
keys = [e[1] for e in entries]
dups = {k for k in keys if keys.count(k) > 1}
print("duplicate keys:", dups if dups else "none")
