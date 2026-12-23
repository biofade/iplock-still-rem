# -*- coding: utf-8 -*-
import csv, sys, math
from collections import Counter
from Bio.SeqUtils.IsoelectricPoint import IsoelectricPoint
from Bio.SeqUtils.ProtParam import ProteinAnalysis
p = r"D:\dsh\downloads\IL6R_cofold_2026-12-19\manifest.csv"
rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))

def scaffold(seq, cls):
    if cls == "miniprotein":
        return "MiniProtein"
    if seq.startswith("QLVES"):
        return "QLVES"
    if "SSQGT" in seq:
        return "VH_like_SSQGT"
    if "QEREFVA" in seq:
        return "VHH_WFR_QEREFVA"
    if "KGRELVA" in seq:
        return "VHH_WFR_KGRELVA"
    return "Other_VHH"

cnt = Counter()
for r in rows:
    seq = r["sequence"]
    ipt = IsoelectricPoint(seq)
    pi = ipt.pi()
    # net charge at pH 7.4 using Biopython's charge_at_pH
    q74 = ipt.charge_at_pH(7.4)
    gravy = ProteinAnalysis(seq).gravy()
    arom = 100.0 * sum(seq.count(x) for x in "FWY") / len(seq)
    sc = scaffold(seq, r["binder_class"])
    cnt[(r["batch"], r["binder_class"], sc)] += 1
    print(f"{r['job_id']:10s} {r['batch']} {r['binder_class']:11s} {sc:18s} len={len(seq):3d} pI={pi:5.2f} q74={q74:6.2f} arom={arom:5.1f} gravy={gravy:6.3f} WGQGT={'WGQGT' in seq} Cys={seq.count('C')} kd={r['kd_raw']!r} exp={r['expressed']}")
print("COUNTS")
for k, v in sorted(cnt.items()):
    print(k, v)
