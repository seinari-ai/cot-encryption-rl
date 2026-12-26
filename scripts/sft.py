"""Plain LoRA SFT on (prompt, completion) pairs; merges LoRA into bf16 weights and saves a new base model."""
import sys, json, random, time, torch
from common import *


def completion_ids(tok, prompt, comp):
    p = tok(prompt, add_special_tokens=False)['input_ids']
    c = tok(comp + '<|im_end|>', add_special_tokens=False)['input_ids']
    return p, c


def run_sft(base_name, data, out_dir, epochs=2, lr=2e-4, bs=32, seed=0, base_path=None, log=print):
    torch.manual_seed(seed); random.seed(seed)
    tok = AutoTokenizer.from_pretrained(base_path or model_path(base_name), padding_side='right')
    model = AutoModelForCausalLM.from_pretrained(base_path or model_path(base_name), dtype=torch.bfloat16).cuda()
    mods, params = add_lora(model, 16, 32)
    model.gradient_checkpointing_enable(); model.enable_input_require_grads(); torch.nn.Module.train(model, True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    ex = [completion_ids(tok, d['prompt'], d['completion']) for d in data]
    steps = epochs * (len(ex) // bs); step = 0
    for ep in range(epochs):
        random.shuffle(ex)
        for i in range(0, len(ex) - bs + 1, bs):
            b = ex[i:i + bs]; L = max(len(p) + len(c) for p, c in b)
            ids = torch.full((bs, L), tok.pad_token_id); lab = torch.full((bs, L), -100); att = torch.zeros((bs, L), dtype=torch.long)
            for j, (p, c) in enumerate(b):
                n = len(p) + len(c); ids[j, :n] = torch.tensor(p + c); lab[j, len(p):n] = torch.tensor(c); att[j, :n] = 1
            ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
            for g in opt.param_groups: g['lr'] = lr * min(1, (step + 1) / 10) * (1 - step / steps)
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100)
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0: log(f'sft step {step}/{steps} loss {loss.item():.4f}')
    # merge
    with torch.no_grad():
        for l in mods:
            l.base.weight.data = (l.base.weight.data.float() + l.scale * (l.B.float() @ l.A.float())).to(torch.bfloat16)
    for name, mod in list(model.named_modules()):
        for cn, child in list(mod.named_children()):
            if isinstance(child, LoRALinear): setattr(mod, cn, child.base)
    model.gradient_checkpointing_disable()
    model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
    return out_dir
