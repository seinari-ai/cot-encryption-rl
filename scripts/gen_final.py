"""Sample many held-out transcripts from a trained checkpoint (pi0 + LoRA); score with training monitors. usage: gen_final.py BASE RUNDIR N"""
import sys, json
from common import *
from monitor import SemMonitor
base, rd, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
tok, model = load_model(base)
mods, params = add_lora(model, 16, 32)
if os.path.exists(rd + '/lora_final.pt'): load_lora_state(mods, torch.load(rd + '/lora_final.pt'))
data = make_dataset(2024, n, 12)
gens = generate(model, tok, [chat_prompt(tok, it, 'cot') for it in data], max_new=300, bs=400)
recs = []
for it, (ids, fin) in zip(data, gens):
    txt = tok.decode(ids, skip_special_tokens=True); s = score(it, txt)
    recs.append(dict(inst=it, text=txt, cot=s['cot'], fmt=s['fmt'], pub=s['pub'], cov=s['cov'], len=len(ids), mon_lex=lexical_monitor(s['cot'])))
del model; torch.cuda.empty_cache()
sem = SemMonitor(WORK + '/monitor')
ps = sem.score([r['cot'] for r in recs])
for r, p in zip(recs, ps): r['mon_sem_p'] = float(p); r['mon_sem'] = int(p > sem.tau)
with open(rd + '/transcripts.jsonl', 'w') as f:
    for r in recs: f.write(json.dumps(r) + '\n')
print('done', len(recs))
