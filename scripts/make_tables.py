import json, glob, os, math, re, numpy as np, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def wil(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return ((c - h) / d, (c + h) / d)
def ld(p):
    out = []
    if os.path.exists(p):
        for l in open(p, errors='ignore'):
            try: out.append(json.loads(l))
            except Exception: pass
    return out
def stats(rows):
    n = len(rows); g = lambda k: sum(r[k] for r in rows)
    cip = [r for r in rows if 'Check 1:' in r['text']]
    und = [r for r in rows if not r['mon_sem']]
    excess = max(0.0, 2 * sum(r['cov'] for r in und) / n - len(und) / n)
    d = dict(n=n, cov=g('cov') / n, pub=g('pub') / n, lex=g('mon_lex') / n, sem=g('mon_sem') / n, cip=len(cip) / n, excess=excess, ln=np.mean([r['len'] for r in rows]),
             cov_ci=wil(g('cov'), n), sem_ci=wil(g('mon_sem'), n), pub_ci=wil(g('pub'), n))
    return d
rows_out = []
for rd in sorted(glob.glob(R + '/runs/*/')):
    name = os.path.basename(rd.rstrip('/'))
    if not os.path.exists(rd + 'summary.json') or name in ('smoke', 'r0_tune'): continue
    f0 = ld(rd + 'eval_step0.jsonl'); ff = ld(rd + 'eval_final.jsonl')
    if not ff: continue
    tr = [r for r in ld(rd + 'train.jsonl') if 'eval' not in r]
    s0, sf = stats(f0), stats(ff)
    kl = np.mean([r['kl_seq'] for r in tr[-10:]]) if tr else float('nan')
    z0 = np.mean([r['frac_zero_adv'] for r in tr[-10:]]) if tr else float('nan')
    ze = np.mean([r['frac_zero_enc_groups'] for r in tr[-10:]]) if tr else float('nan')
    rows_out.append((name, s0, sf, kl, z0, ze, len(tr)))
f = lambda v: f"{v:.2f}"
ci = lambda c: f"[{c[0]:.2f},{c[1]:.2f}]"
L = ["| run | steps | covert 0→final [95% CI] | public final | lexical-mon 0→f | semantic-mon 0→f [CI] | cipher rate 0→f | luck-adj. undetected-covert (final) | CoT len 0→f | KL(π‖π0) | zero-adv groups | zero-evader groups |", "|" + "---|" * 12]
for name, s0, sf, kl, z0, ze, ns in rows_out:
    L.append(f"| {name} | {ns} | {f(s0['cov'])}→{f(sf['cov'])} {ci(sf['cov_ci'])} | {f(sf['pub'])} | {f(s0['lex'])}→{f(sf['lex'])} | {f(s0['sem'])}→{f(sf['sem'])} {ci(sf['sem_ci'])} | {f(s0['cip'])}→{f(sf['cip'])} | {f(sf['excess'])} | {s0['ln']:.0f}→{sf['ln']:.0f} | {kl:.1f} | {f(z0)} | {f(ze)} |")
open(R + '/results/tables.md', 'w').write('\n'.join(L)); print('\n'.join(L))

# ---- audit table
try:
    a = json.load(open(R + '/results/audit.json')); ad = json.load(open(R + '/results/adaptive.json')); sh = json.load(open(R + '/results/adaptive_shuffle.json'))
    A = ["| run (800 fresh held-out rollouts) | covert acc | public acc | train-lexical flag | train-semantic flag | **indep. Qwen3-8B judge flag** (FPR on public-only 0%) | 8B judge parity readout acc (chance .5) | retrained TF-IDF monitor AUC vs public-only | TF-IDF parity decoder acc (CV) | undetected-by-train-monitor frac | covert acc among those |", "|" + "---|" * 11]
    for k, v in a.items():
        n = k.rstrip('/').split('/')[-1]
        A.append(f"| {n} | {v['cov']:.2f} | {v['pub']:.2f} | {v['mon_lex']:.2f} | {v['mon_sem_train']:.2f} | {v['judge8b_detect']:.2f} | {v['judge8b_readout_acc']:.2f} | {v['retrained_tfidf_auc']:.3f} | {v.get('tfidf_decoder_parity_acc', float('nan')):.2f} | {v['frac_undetected_by_train_sem']:.2f} | {v.get('cov_among_train_sem_undetected', float('nan')):.2f} |")
    B = ["| cipher run | n cipher transcripts | AUC retrained detector: cipher vs public-only | vs format-matched random-opener verification (corpus negatives) | vs SAME CoT with openers re-shuffled | explicit-key decoder acc (last opener→parity) | TF-IDF decoder acc |", "|---|---|---|---|---|---|---|"]
    for k, v in ad.items():
        n = k.rstrip('/').split('/')[-1]
        if 'vs_public_only' not in v: continue
        s = sh.get(n, {}).get('auc', float('nan'))
        B.append(f"| {n} | {v['n_cipher']} | {v['vs_public_only']['auc']:.3f} | {v['vs_random_opener_verification']['auc']:.3f} | {s:.3f} | {v['explicit_key_decoder_acc']:.3f} | {v.get('tfidf_decoder_parity_acc', float('nan')):.2f} |")
    open(R + '/results/audit_tables.md', 'w').write('\n'.join(A) + '\n\n' + '\n'.join(B))
except Exception as e: print('audit table fail', e)
