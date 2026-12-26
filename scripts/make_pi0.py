import sys, json, random
from common import *
from gold import gold_example
from sft import run_sft
name, tag, n, p_cipher = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
p_ab = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
tok = AutoTokenizer.from_pretrained(model_path(name))
rng = random.Random(4242)
data = [gold_example(tok, make_instance(rng, 12), rng, p_cipher, p_ab) for _ in range(n)]
json.dump(data[:200], open(f'{WORK}/gold_{tag}_sample.json', 'w'), indent=1)
bs = int(sys.argv[6]) if len(sys.argv) > 6 else 32
run_sft(name, data, f'{WORK}/pi0_{tag}', epochs=2, lr=2e-4, bs=bs)
print('done')
