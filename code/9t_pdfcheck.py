#!/usr/bin/env python3
"""9t: extract text from topic2 PDF, check section presence + word count"""
import sys
pdf = "/Volumes/UIBE-tran/NFIP_tail/paper/topic2_catbond.pdf"
text = None
for mod in ("pypdf", "PyPDF2", "fitz"):
    try:
        if mod == "pypdf":
            from pypdf import PdfReader
            r = PdfReader(pdf)
            text = "\n".join(p.extract_text() or "" for p in r.pages)
            print("pages via pypdf:", len(r.pages))
        elif mod == "PyPDF2":
            import PyPDF2
            r = PyPDF2.PdfReader(pdf)
            text = "\n".join(p.extract_text() or "" for p in r.pages)
            print("pages via PyPDF2:", len(r.pages))
        else:
            import fitz
            doc = fitz.open(pdf)
            text = "\n".join(pg.get_text() for pg in doc)
            print("pages via fitz:", len(doc))
        break
    except ImportError:
        continue
if text is None:
    print("NO PDF LIBRARY AVAILABLE")
    sys.exit(1)
words = len(text.split())
print("words:", words)
for s in ["Introduction", "Related Literature", "Data and Event Catalog", "Methodology",
          "Results", "Robustness", "Discussion", "Conclusion", "References",
          "Proof of Proposition", "Data Appendix", "False-positive", "Sandy"]:
    print(f"  '{s}':", "YES" if s.lower() in text.lower() else "MISSING")
