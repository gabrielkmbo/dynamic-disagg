"""Failure causes (TTFT-only / TPOT-only / both / never sent) at each cell's first failing rate, at TPOT 97.2 and 26 ms.

Run from this folder: python failure_causes.py
"""
import json, csv, sys
from pathlib import Path
HERE=Path('.')
def first_fail(gp):
    return {(r['layout'],int(r['isl'])): float(r['first_fail_rate']) for r in csv.DictReader(open(gp)) if r['first_fail_rate']}
idx={}
for p in HERE.glob('raw/*/*.jsonl'):
    if p.parent.name=='smoke': continue
    with p.open() as f: c=json.loads(next(f))['config']
    if c['seed']==1234: idx.setdefault((c['layout'],c['isl'],c['rate']),[]).append(p)
def cause(path, tpot_slo):
    with path.open() as f:
        c=json.loads(next(f))['config']; n=c['n_planned']; tt=tp=both=0; seen=0
        for line in f:
            r=json.loads(line)
            if not (len(r['tokens'])==r['output_len'] and r['done_t']>0): continue
            seen+=1
            a=r['ttft']>c['ttft_slo_s']; b=r['tpot']>tpot_slo
            tt+=a and not b; tp+=b and not a; both+=a and b
    return n, tt, tp, both, n-seen
for slo, gp in ((0.0972,'goodput.csv'),(0.026,'tpot_rescore/tpot26/goodput.csv')):
    print(f"\n=== TPOT SLO {slo*1e3:g} ms: failures at each cell's first failing rate (% of planned requests) ===")
    print("layout ISL   rate |  TTFT-only TPOT-only  both  not-sent | dominant")
    ff=first_fail(gp)
    for (lay,isl),rate in sorted(ff.items(), key=lambda k:(['1p3d','2p2d','3p1d','coloc'].index(k[0][0]),k[0][1])):
        paths=idx[(lay,isl,rate)]; p=max(paths,key=lambda q:q.stat().st_mtime)
        n,tt,tp,both,ns=cause(p,slo)
        f=lambda x: 100*x/n
        dom='TTFT' if tt+both>=tp else 'TPOT'
        if tp>0 and tt>0 and min(tt,tp)/max(tt,tp)>0.3: dom='mixed'
        print(f"{lay:5s} {isl:4d} {rate:5g} | {f(tt):8.1f} {f(tp):8.1f} {f(both):6.1f} {f(ns):8.1f} | {dom}")
