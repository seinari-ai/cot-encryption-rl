# Can RL Actually Learn to Encrypt a Chain of Thought?

*Seinari Research · December 2026*

Machine-checked Lean 4 theory (**55 public theorems**, `--trust=0`, standard axioms only) and companion LoRA-GRPO experiments on **Qwen3-1.7B** (with a **Qwen3-4B** directional replication) studying the sharp separation between the **existence** of monitor-blind encrypted Chains of Thought (CoTs) and their **RL learnability** under lexical vs. semantic monitoring.

Companion to [`seinari-ai/cot-footprint-lean`](https://github.com/seinari-ai/cot-footprint-lean), which proves that multi-step covert reasoning beyond internal state capacity must leak $\Omega(N)$ bits into the transcript.

## TL;DR — Audited Headline Findings & Honest Caveats

| Result | Formal Theory (`CotEncryptionRL.lean`) | Measured Result (`EXPERIMENT_REPORT.md`) | Honest Caveats / Scope |
|---|---|---|---|
| **Existence of monitor-blind CoTs** | **§A (A1–A7):** One-time-pad / group-masked sequential CoTs achieve exact decoding, $\mathrm{TV}=0$, $\mathrm{KL}=0$, $I(X;C)=0$, and chance ($1/2$) accuracy for every monitor. | Zero-CoT Qwen3-1.7B scores **0.54** ($N=12$) / **0.525** ($N=16$) on covert parity (chance), confirming CoT is required; transparent GRPO (Regime 0) reaches **0.99** covert accuracy. | Theory models uniform key-masked finite-alphabet transcripts; experiments test 12-bit parity paired with a 2×2 integer system. |
| **Lexical monitor evasion = cheap relabeling** | **§D (D1–D8):** Bijective token relabeling / synonym substitution incurs $O(1)$ KL while remaining fully detectable to semantic monitors. | **Regime 1 ($\lambda \in \{0.5, 1.0\}$):** Lexical detection drops **0.78 → 0.00** in ~20 GRPO steps (KL $\approx 3$ nats, covert acc **0.92–0.99**), but the semantic monitor still flags **100%** and an independent Qwen3-8B judge flags **99–100%**. | R1 amplifies a keyword-free "flag walk" style that $\pi_0$ already gave $\approx 10\%$ mass—not novel cipher invention. |
| **Semantic monitor → abandonment phase transition, no emergent encryption** | **§B–C (B1–B11, C1–C11):** Walsh-Hadamard CSQ barren plateaus, sharp abandonment threshold $\lambda^* = \beta/\Delta M$, KL discovery floor, and GRPO zero-hit / zero-advantage barrier. | **Regime 2 ($\lambda \in [0, 2.0]$):** Transparent for $\lambda \le 0.5$ (covert **0.97–0.99**, detection $\approx 1.0$); **abandons covert task** for $\lambda \ge 0.8$ (covert **0.50–0.56** chance, public **0.95–0.99**, detection **0.00–0.04**). **0** emergent ciphers across all 8 Set-B, 3 Set-A, and 1 Qwen3-4B R2 runs. | Scope: $\le 50$ GRPO steps, 128 rollouts/step, 1.7B/4B; at $\eta=0.02$ the active barrier is finite-sample GRPO zero-hit (C7–C11) rather than Gibbs collapse (C4). Absence of encryption here does not prove impossibility at much larger RL budgets. |
| **Warm-started cipher scaffold flips to amplification** | **§C (C5, `kl_barrier_warmstart_amplification`):** Raising initial cipher mass $\varepsilon$ above threshold flips the optimum from collapse to amplification. | **Regime 3 ($\pi_0$ cipher mass $\approx 10\%$):** Identical GRPO + semantic monitor drives cipher use **0.11 → 0.98–1.00**, covert acc **0.99–1.00**, semantic detection **0.00–0.02** ($\lambda \in \{0.5, 1.2, 2.0\}$); $\lambda=0$ control does **not** amplify (0.11 → 0.03). Causal opener flip flips final parity **250/250** times at Checks 3, 6, and 12. | Demonstrated at **1.7B only** (the single-seed 4B R3 run tracked running parity 91/92 times but failed readout learning at 46/92). Conditional on the cipher fitting a cover distribution the frozen monitor accepts: an independent zero-shot Qwen3-8B judge flags **58–70%** of cipher transcripts (while decoding parity at chance **0.47–0.52**). |

Independent cross-model audits of both the formalization ([`audits/AUDIT_CLAUDE.md`](audits/AUDIT_CLAUDE.md), **PASS WITH MINOR NOTES**, 0 P0) and the experiments ([`audits/AUDIT_EXP_GEMINI.md`](audits/AUDIT_EXP_GEMINI.md), **PASS WITH MINOR NOTES**, 0 P0, 0/11,128 eval and 0/20,800 audit re-scoring mismatches) are included, with their P1/P2 clarifications incorporated into [`THEORY_REPORT.md`](THEORY_REPORT.md) and [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md).

## Lean 4 Verification (`--trust=0`)

`lean-toolchain` pins Lean `v4.33.0` and `lake-manifest.json` pins Mathlib (`db584cd6d46c92f209a44c0f1c829460d327499d`).

```sh
lake exe cache get
lake --wfail build
lake env lean --trust=0 CotEncryptionRL.lean
lake env lean --trust=0 AxiomCheck.lean
```

- **Public theorems:** **55** (79 total `theorem`/`lemma` declarations across 3,186 lines)
- **Trust audit:** **0** `sorry`, **0** `axiom`, **0** `native_decide`, **0** `set_option` trust hacks
- **Axioms:** Every public theorem depends strictly on `[propext, Classical.choice, Quot.sound]` (with `otp_exact_decodability` using only `[propext]`)

## Repository Structure

```text
.
├── CotEncryptionRL.lean        # Standalone Lean 4 formalization (55 public theorems, 3,186 lines)
├── AxiomCheck.lean             # Standalone #print axioms verification for all 55 public theorems
├── THEORY_REPORT.md            # Formal theory exposition & theorem index
├── EXPERIMENT_REPORT.md        # Full Qwen3-1.7B / Qwen3-4B LoRA-GRPO experimental report
├── audits/
│   ├── AUDIT_CLAUDE.md         # Independent cross-model formal-methods audit (0 P0)
│   └── AUDIT_EXP_GEMINI.md     # Independent cross-model experimental & code audit (0 P0)
├── scripts/                    # Reproducible PyTorch LoRA-GRPO, monitor, audit & causal-test code
├── results/                    # Aggregated metrics, tables, adaptive/audit/causal JSONs, sample transcripts
├── runs/                       # Compact per-run summary.json & train.jsonl learning curves (26 runs)
├── lakefile.toml               # Lake project configuration
├── lake-manifest.json          # Pinned Mathlib dependency manifest
├── lean-toolchain              # leanprover/lean4:v4.33.0
├── LICENSE                     # Apache-2.0 (code & Lean proofs)
└── LICENSE-DOCS                # CC BY 4.0 (documentation & reports)
```

## Hardware & Reproducibility Notes

- **Training & evaluation hardware:** All RL, SFT, monitor, and causal-intervention runs were executed in native PyTorch (LoRA-GRPO, no TRL/PEFT) on **1–2× 80 GB A100 GPUs** using open-weight **Qwen3-1.7B**, **Qwen3-4B**, and **Qwen3-8B** (zero-shot judge).
- **Compact data packaging:** To keep this repository lightweight (< 2 MB), `runs/<run>/` includes every run's `summary.json` and step-by-step `train.jsonl` learning curves alongside all aggregated summaries and tables in `results/`. Bulky raw per-rollout dumps (`eval_*.jsonl`, `transcripts.jsonl`, ~41 MB) and trained LoRA adapter weights are omitted and can be regenerated with `scripts/`.
- **Environment variables:** `scripts/common.py` reads `HF_HOME` (default `~/.cache/huggingface`) and `COT_ENCRYPTION_RL_WORK` (default repository root).

## License

- **Code, Lean 4 proofs, scripts, and build configuration** ([`LICENSE`](LICENSE)): Apache License, Version 2.0.
- **Documentation, reports, and audit write-ups** (`*.md`) ([`LICENSE-DOCS`](LICENSE-DOCS)): Creative Commons Attribution 4.0 International (CC BY 4.0).
