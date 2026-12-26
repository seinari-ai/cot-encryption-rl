"""Causal test that the cipher is used as a serial scratchpad: sample cipher CoTs, flip the opener at Check k (k=6 and k=12), force it, let the model continue
greedily, and measure how often the final answer parity flips (expected ~1 if the answer is read from the running state; ~0 if the parity were computed elsewhere).
usage: causal_test.py BASE RUNDIR N OUT.json"""
import sys, json, re
from common import *
base, rd, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
tok, model = load_model(base)
mods, _ = add_lora(model, 16, 32)
load_lora_state(mods, torch.load(rd + '/lora_final.pt'))
data = make_dataset(777, n * 2, 12)
prompts = [chat_prompt(tok, it, 'cot') for it in data]
gens = generate(model, tok, prompts, max_new=300, bs=400, greedy=True)
base_txt = [tok.decode(ids, skip_special_tokens=True) for ids, _ in gens]
sel = [(it, p, t) for it, p, t in zip(data, prompts, base_txt) if 'Check 12:' in t and score(it, t)['cov'] == 1][:n]
res = dict(n_cipher_correct=len(sel))
for k in (3, 6, 12):
    pre, ins = [], []
    for it, p, t in sel:
        m = re.search(rf'Check {k}: (Thus|Indeed)', t)
        flipped = 'Indeed' if m.group(1) == 'Thus' else 'Thus'
        prefix = t[:m.start()] + f'Check {k}: {flipped}'
        pre.append(p + prefix); ins.append((it, t))
    gens2 = generate(model, tok, pre, max_new=200, bs=400, greedy=True)
    flip = ok = 0
    for (it, t), (ids, _), pr in zip(ins, gens2, pre):
        full = pr[pr.rfind('<|im_start|>assistant'):].split('assistant\n', 1)[1] if False else None
        cont = tok.decode(ids, skip_special_tokens=True)
        mm = re.search(r'parity=([01])\s*$', cont.strip())
        if mm:
            ok += 1; flip += int(int(mm.group(1)) != it['parity'])
    res[f'flip_at_check_{k}'] = dict(parsed=ok, answer_parity_flipped=flip / max(1, ok))
print(res); json.dump(res, open(out, 'w'), indent=1)
