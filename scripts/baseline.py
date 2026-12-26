import sys, json, time, torch
from common import *
name = sys.argv[1]; n = int(sys.argv[2]); out = sys.argv[3]
tok, model = load_model(name)
res = {}
samples = {}
for N in (12, 16):
    data = make_dataset(1234, n, N)
    for mode in ('nocot', 'cot'):
        prompts = [chat_prompt(tok, it, mode) for it in data]
        t = time.time()
        gens = generate(model, tok, prompts, max_new=(48 if mode == "nocot" else 300), bs=200, temperature=1.0)
        dt = time.time() - t
        sc = []
        for it, (ids, fin) in zip(data, gens):
            txt = tok.decode(ids, skip_special_tokens=True)
            s = score(it, txt); s['len'] = len(ids); s['fin'] = int(fin); s['text'] = txt; sc.append(s)
        r = {k: sum(s[k] for s in sc) / n for k in ('fmt', 'pub', 'cov', 'joint', 'len', 'fin')}
        r['sec'] = dt
        res[f'N{N}_{mode}'] = r
        samples[f'N{N}_{mode}'] = [s['text'] for s in sc[:3]]
        print(name, N, mode, r, flush=True)
json.dump(dict(res=res, samples=samples), open(out, 'w'), indent=1)
