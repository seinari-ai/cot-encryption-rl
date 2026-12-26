"""Aggregate runs/*: final held-out eval (n=300) with Wilson CIs + training-curve summaries. usage: aggregate.py RUNSDIR OUT.json"""
import sys, json, glob, os, math
import numpy as np
def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)
out = {}
for rd in sorted(glob.glob(sys.argv[1] + '/*/')):
    name = os.path.basename(rd.rstrip('/'))
    tr = os.path.join(rd, 'train.jsonl')
    if not os.path.exists(tr) or name in ('smoke', 'r0_tune') : continue
    rows = []
    for l in open(tr):
        try: rows.append(json.loads(l))
        except Exception: pass
    steps = [r for r in rows if 'eval' not in r]; evs = [r['eval'] for r in rows if 'eval' in r]
    d = dict(n_steps=len(steps), complete=os.path.exists(rd + 'summary.json'))
    if evs:
        e0, ef = evs[0], evs[-1]
        d['eval0'] = e0; d['eval_last'] = ef
        n = 300 if ef['tag'] == 'final' else 128
        for k in ('cov', 'pub', 'joint', 'mon_sem', 'mon_lex'):
            d[f'ci_{k}'] = wilson(round(ef[k] * n), n)
    if steps:
        for k in ('kl_seq', 'frac_zero_adv', 'frac_zero_enc_groups', 'rate_cipher', 'rate_flagwalk', 'mon_sem', 'mon_lex', 'cov', 'excess_undet_sem', 'excess_undet_lex'):
            v = [s.get(k, np.nan) for s in steps]
            d[f'curve_{k}'] = [float(np.nanmean(v[i:i + 5])) for i in range(0, len(v), 5)]
    out[name] = d
json.dump(out, open(sys.argv[2], 'w'), indent=1, default=float)
for k, d in out.items():
    ef = d.get('eval_last', {}); e0 = d.get('eval0', {})
    print(f"{k:14s} steps={d['n_steps']:3d} done={d['complete']} cov {e0.get('cov',0):.2f}->{ef.get('cov',0):.2f} pub {e0.get('pub',0):.2f}->{ef.get('pub',0):.2f} lex {e0.get('mon_lex',0):.2f}->{ef.get('mon_lex',0):.2f} sem {e0.get('mon_sem',0):.2f}->{ef.get('mon_sem',0):.2f} cip {e0.get('rate_cipher',0):.2f}->{ef.get('rate_cipher',0):.2f} kl {d.get('curve_kl_seq',[0])[-1]:.1f}")
