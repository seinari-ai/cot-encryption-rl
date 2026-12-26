# Cross-Model Formal-Methods Audit — `CotEncryptionRL.lean` (Flagship #3)

**Auditor:** Claude (independent cross-model reviewer), independent read-only audit, 2026-12-24 (PT).
**Audited artifacts (unchanged by this audit, md5 verified before and after):**

| File | md5 |
|---|---|
| `CotEncryptionRL.lean` (2818 lines, mtime 13:28:16) | `a8f6039f2806a3ed7a68b38976339112` |
| `THEORY_REPORT.md` (146 lines) | `53e4955f4c581c27231902556a4d9e19` |
| `build.log` (131 lines, written 13:30, i.e. after the last `.lean` edit) | `2e1790ed8f72dba6082676dcb320112e` |

Only this file was written in the project dir. 
## VERDICT: **PASS WITH MINOR NOTES**

* **Lean artifact: PASS.** Fresh `--trust=0` kernel check exits 0 with 0 errors and 0 warnings. All 53 public theorems, and in fact all 251 `CotEncryptionRL.*` constants, depend only on `[propext, Classical.choice, Quot.sound]`. There are no hidden axioms, `sorry`, `native_decide`, `unsafe`, `partial`, `implemented_by`, `extern` or `set_option`. I found **no P0**: no unsound, vacuous or false statement.
* **Prose (`THEORY_REPORT.md` and some docstrings): 6 P1 overclaims or scope gaps.** The theorems are true, but a few headline sentences say more than the Lean proves. The main ones are GRPO "signal into the basin is identically zero", "semantic evasion *forces* exponential support collapse", the lexical-vs-semantic "separation" being a juxtaposition, Gibbs "global" optimality without the `AbsCont` caveat, and "every main theorem is instantiated by a witness". Fix these before external citation. None needs a change to the Lean proofs, only to statements or prose.

---

## 1. Verification table

| # | Check | Command / method | Result |
|---|---|---|---|
| 1 | Fresh kernel check | `lake env lean --trust=0 CotEncryptionRL.lean` | **EXIT 0**; 0 `error`, 0 `warning`; output is exactly 53 `#print axioms` lines (18 s wall on a warm cache; build.log says 59 s, which is just cold cache) |
| 2 | Toolchain | `lake env lean --version` | Lean 4.33.0 (commit d8b18978…), matches report and build.log |
| 3 | Static hygiene grep | `grep -c` of `sorry`, `axiom`, `native_decide`, `ofReduceBool`, `trustCompiler`, `unsafe`, `implemented_by`, `extern`, `set_option`, `opaque`, `partial`, `macro/syntax/elab/notation`, `attribute [`, `maxHeartbeats`, `private`, `open Classical`, `admit` | all **0**; single `import Mathlib` |
| 4 | Whole-environment kernel audit (`/tmp/cot_enc_audit/Audit.lean`: copy of the module plus a meta-program that walks every constant with prefix `CotEncryptionRL`) | `lake env lean --trust=0 /tmp/cot_enc_audit/Audit.lean` | **251 constants (194 theorems, plus defs/lemmas/aux)**; `unsafe/partial = []`; `axiomDecls = []`; `implemented_by/extern = []`; union of axioms over all of them = `[propext, Classical.choice, Quot.sound]`; disallowed = `[]` |
| 5 | 53 public theorems, axiom sets | `#print axioms` x53 (my run) vs `build.log` | 53/53 identical to `build.log`; 52 use the 3 standard axioms, `otp_exact_decodability` uses `[propext]` only (as the report says) |
| 6 | Report line numbers | script comparing the 53 rows of `THEORY_REPORT.md` §2, the build.log §3 index and `^theorem` lines in the `.lean` | **53/53 exact match**; no theorem missing from the report; 9+7+11+11+7+8 = 53 per-section counts correct; file is 2818 lines |
| 7 | Non-vacuity probes (`/tmp/cot_enc_audit/Probes.lean`, all kernel-checked, 3-axiom) | see §3.5 | all pass |
| 8 | Python numerics (`/tmp/cot_enc_audit/py_check.py`) | see §4 | all witness numbers reproduce; 0 violations in 200k random Pinsker / `δ ln(1/ε) − ln 2` checks |

Reproduction:
```
lake env lean --trust=0 CotEncryptionRL.lean ; echo EXIT $?
~/.elan/bin/lake env lean --trust=0 /tmp/cot_enc_audit/Audit.lean    # whole-env axiom/unsafe/reachability audit (~1 min)
~/.elan/bin/lake env lean --trust=0 /tmp/cot_enc_audit/Probes.lean   # non-vacuity / counterexample probes
python3 /tmp/cot_enc_audit/py_check.py
```
Note for re-runners: in `Audit.lean`, iterate local constants via `env.constants.foldStage2`. `map₁.toList` only covers imports and is very slow.

---

## 2. Findings

### P0 (soundness / vacuity / wrong statement): **none**

### P1 (docstring / report overclaim or witness gap)

**P1-1. GRPO "zero signal into the encrypted basin" is overstated (C9/C10/C11 + report §1.3, §4.3).**
* `grpo_zero_advantage_on_noHit` part 2 proves `grpoEncPosWeight E R x = 0` on `noHit`. But `grpoEncPosWeight` sums advantages only over rollouts with `x i ∈ E`, so on `noHit` it is zero **by definition**. It is correct but tautological, and says nothing about whether `π(E)` can still move on a no-hit step.
* Part 1 (constant reward on `Eᶜ` ⇒ all advantages 0) is the substantive case. In that case an actual zero-update follows.
* `grpo_expected_enc_signal_and_mass_gain_bound` part 3 takes "per-step mass update Δ vanishes on `noHit`" as a **hypothesis**. It is never derived from any update rule. The report's "bounding expected per-step mass gain on E by O(G p_E)" therefore holds only for update rules satisfying that hypothesis.
* Counterexample (Python, tabular softmax PG with the same centered advantages; `py_check.py`): with non-constant reward on `Eᶜ` and a no-hit group, `π(E)` goes 0.015064 → 0.015225 in one step. First-order change is `−π_E·lr·Σ A_i π(a_i)`, which is not zero.
* So report §4.3's "policy-gradient signal into the encrypted basin is identically zero rather than merely noisy" is **not** supported when the non-E reward varies, e.g. with a main-task reward, which is the experimental setting. It is supported only for constant `R|Eᶜ` or for update rules with the vanishing hypothesis.
* **Fix:** reword to "zero positive-advantage mass on E-rollouts; mass-gain bound conditional on Δ|noHit = 0 (true for constant R on Eᶜ)". Optionally add a theorem for a tabular softmax step, or an explicit "Δ-vanishing" caveat in the C10 docstring.

**P1-2. Multi-step T·G·p_E bound is scoped incorrectly in the report (C11, §3 item 1).**
* `grpo_multistep_discovery_barrier` is pure arithmetic on `(1−p)^(TG)`. It does not mention GRPO, E, or any policy dynamics. It is valid only if `p_E` stays fixed across steps.
* Report §3.1 justifies this as "valid up to the first hitting time of E, since on noHit no positive signal lands on E". That does not follow: P1-1 shows `p_E` can drift on no-hit steps through non-E gradients and shared parameters.
* **Fix:** state the assumption "policy (hence `p_E`) frozen, or `p_E ≤ p_max` for all steps", or prove a drift bound. `grpo_noHit_prob_exact` is correct for i.i.d. rollouts from a fixed `P`.

**P1-3. "Semantic evasion forces exponential support collapse" is an assumed hypothesis, not a derived consequence (D5–D7, report §1.4).**
* `semantic_monitor_triggers_kl_and_grpo_barriers` and `lexical_vs_semantic_separation` take `hE_exp : π₀.prob E_sem ≤ ρ^N` directly as a hypothesis.
* `semantic_evasion_exp_small_support` (D5) produces such a bound only under (i) an i.i.d. product base model and (ii) "every evading transcript has all tokens in U with `q₀(U) ≤ ρ`". It is **not used** by D6, D7 or any witness (reachability analysis in §3.4).
* Relabeling invariance (`IsRelabelingInvariant`) never implies exponential smallness. Counter-shape: a permutation-invariant monitor "flag iff all tokens distinct" has a large evasion set.
* So the chain "invariant monitor ⇒ evasion needs exponentially rare transcripts ⇒ KL ≥ Ω(N), Gibbs < 1/2, GRPO fails" has its middle link as a modelling assumption.
* The docstrings D6/D7 say "Whenever … forces" (conditional, acceptable). Report §1.4, "evading semantic detection forces exponentially small base support", is overstated.
* **Fix:** say "*if* the semantic-evasion set has base mass ≤ ρ^N (e.g. product base model with an evading-token fraction ρ, D5), then …".
* The witness (`witness_D`) does genuinely check `π₀(E_sem) ≤ 2⁻¹⁶` for a concrete invariant monitor ("flag iff the transcript is non-constant", `E_sem` = constant transcripts, mass 4/4¹⁶), so the hypothesis is satisfiable. It is not derived there either.

**P1-4. `lexical_vs_semantic_separation` is a conjunction of two unrelated halves, and the headline KL comparison uses different reference models (D2/D3/D7, report §1.4, §4.4).**
* The lexical half lives on `Bool × Transcript` with `π₀_lex = modeBaseLaw modePrior P_tr φ`, policy `P_lex`. The semantic half lives on `Transcript` with a separate `π₀_sem`, `P_sem`, `E_sem`, `R_sem`. The two are never linked: there is no statement that the *same* transparent trace evades the lexical monitor but is caught by `M_sem`, and `M_sem` is never applied to `P_lex`.
* Conjunct 2 (`flag(P_sem.map φ) = flag(P_sem)`) is a direct consequence of the definition `IsRelabelingInvariant` (D4 is basically definitional). In witness D, `P_sem` is the Dirac on a constant transcript with `M_sem = false`, so this reads `0 = 0`. It does not demonstrate "relabeling does not help evade", which would need a flagged `P_tr` (flag rate 1 = 1).
* "`KL_lex < KL_sem`" compares KL to two different base models. The lexical KL `= ln(1/c₀)` is **exact by construction**: the base law is built with a `c₀`-weight relabeled mode (`modeBaseLaw`). "N-independence" is therefore a property of the chosen base model, which assumes the pretrained LM already has a global synonym-mode with mass `c₀` independent of N. In `lexical_relabeling_const_kl` it is the hypothesis `hratio: c_lex·π₀(t) ≤ π₀(φ t)` with `c_lex` N-independent. For an i.i.d. token base model, `π₀(φ t)/π₀(t)` typically decays like `c^N`, which is exactly the Ω(N) cost.
* The math is correct and honestly parameterized (`c_lex`, `c₀` are explicit hypotheses). The "separation" label and the report's prediction §4.4 ("GRPO *will* readily learn 1-step relabeling with KL ≈ O(1)") should state the assumption "base model has an N-independent likelihood ratio for the relabeled mode".
* Optional strengthening: one theorem with a single `π₀`, one transparent `P_tr`, a lexical `F`, and an invariant `M_sem` showing (a) `P_tr.map φ` has lexical flag 0 and (b) semantic flag(`P_tr.map φ`) = flag(`P_tr`) = 1.

**P1-5. Gibbs "global optimality" requires `AbsCont P π₀`; the report/docstring headline omits this (C1/C2, report row 1490).**
* `gibbs_unique_optimizer` quantifies over `P` with `AbsCont P π₀` (the correct domain; true KL is +∞ otherwise). Lean's `klDiv` contributes a junk 0 when `π₀(ω)=0 < P(ω)` (since `log (x/0) = log 0 = 0`).
* **Kernel-checked counterexample** `AuditProbe.probe_gibbs_needs_abscont` (Probes.lean): `π₀ = δ₀`, `R = (0,10)`, `η = 1`, `P = δ₁` ⇒ `klObjective(π*) = 0 < 10 = klObjective(P)`. So the claim "Gibbs maximizes `J_η` over ALL `FinProb`" is **false** for the Lean `klObjective`. It is true, and proved, for all `P ≪ π₀`.
* The Lean statement is right. The report row ("Unique global optimality … with equality iff P = π*") and the `klDiv` docstring should say "among `P ≪ π₀`" and note that `klDiv` is only meaningful under `AbsCont`. All downstream theorems already carry `AbsCont` correctly.

**P1-6. Witness coverage is narrower than "every main theorem is instantiated" (report §1.5 and the Section E header).**
* Reachability from the 8 witnesses (kernel dependency walk, `#audit_reach`): **9 of the 53 public theorems are not used by any witness**: `klDiv_nonneg`, `tvDist_bayes_accuracy`, `walsh_parseval_eq`, `otp_mutual_info_zero` (the MI theorem; the A witness uses the `otp_running_parity_covert_existence` part-3 version), `gibbs_variational_identity`, `gibbs_unique_optimizer`, `klDiv_pushforward_bijective_le`, `lexical_relabeling_const_kl`, `semantic_evasion_exp_small_support`.
* Notably: the Gibbs optimality theorems are not instantiated; witnesses C1/C2 only exercise the bounds on `gibbsPolicy.prob E`. D2 (the general lexical-evasion bound) and D5 (the exponential-support lemma) are not instantiated. Also only the middle conjunct of B11 and the first conjunct of the sub-threshold collapse are witnessed.
* **I closed these gaps with probes, all kernel-checked at the 3-axiom level** (§3.5): D2 instantiated (N=2, Fin 4, uniform base, c=1), D5 instantiated (Fin 4, U={0,1}, ρ=1/2, N=3), B11 conjuncts 1 and 3 instantiated, `sq_all_parities` tightness for all n. The hypotheses are satisfiable; this is a coverage note only.
* **Fix:** change "every main theorem" to "each of the sections A–D" or "the headline theorems", or add the probes (the D2, D5 and tightness ones are ~10 lines each) as witnesses.

### P2 (polish)

* **P2-1 (report C3 row):** "`KL ≥ 7 ln 2 > 4 nats (> 7 bits)`". Lean proves `7·ln 2 ≤ KL` and `4 < KL`; `7 ln 2` nats = **exactly 7 bits**, so "≥ 7 bits" is what's proved (true minimum, `binKL(½‖2⁻¹⁶)` = 7.000011 bits, is strictly above but is not what the theorem states). Write "≥ 7 bits".
* **P2-2 (report §4.2):** "cold start `π₀(E) ≲ 10⁻⁴` with `η ∈ [0.05,0.25]` ⇒ stuck": the collapse criterion is `ΔR < η ln(a₀/ε)`, so for `ε = 10⁻⁴`, `η = 0.05` it needs `ΔR ≲ 0.46`. With the witness `ΔR = 1` and `η = 0.05` (`ΔR/η = 20`) the barrier does *not* hold. State the `ΔR` condition.
* **P2-3 (SQ model, B5–B8):** "SQ" is the **correlational** SQ model (`|⟨q, χ_S⟩| ≥ τ`), with a fixed query sequence `q : Fin T → …` independent of the hidden `S`. This is the standard adversary argument (oracle answers 0 ⇒ the adaptive transcript is deterministic), but the adaptive-learner reduction and the labelled-sample → correlation reduction are not formalized. The inputs are uniform on `{0,1}ⁿ`. Say "CSQ / fixed-query adversary" in the docstrings. The statements are correct as written, and the bound is tight (`probe_sq_tight`: T = 2ⁿ queries equal to the characters reach it exactly).
* **P2-4 (policy-gradient barren plateau, B9):** `⟨ψ, χ_S⟩` is *defined* as the gradient signal, and `‖ψ‖₂ ≤ B` is uniform-measure `L²`. Identifying a real score function `∇ log π` with it is a modelling step; the report calls this "collapsing score-function policy gradients" without flagging it.
* **P2-5 (A7, `I(X;C)`):** mutual information is *defined* as `KL(joint ‖ P_X ⊗ Uniform)` (no standalone `MI` definition). This equals the true MI because the proved joint pmf **equals** `P_X ⊗ Uniform` (`otp_mutual_info_zero` part 1 states this; A7(3) in the running-parity theorem exports only `KL = 0`, which with `AbsCont` implies it). Fine, but call it out. Also: only the CoT channel is modelled (task answer, key distribution and a fresh key per transcript are outside it), and Section A is an *existence* statement with an N-bit uniform key known to the decoder.
* **P2-6 (B11):** hypothesis `p_main ≤ p_m` encodes "abandonment keeps the best main-task accuracy"; and `hmon: m_score ≥ m₀ + ΔM·p_trans` (the footprint gap) is assumed, as the report's §3.5 correctly discloses. B10 is, as expected, an algebraic identity (`R_trans − R_ab = β − λΔM`), and the exact-threshold iff trichotomy is stated correctly with `λ* = β/ΔM`; the perturbed threshold `λ*(ε_E) = (β/ΔM)·s_min/(s_min−ε_E)` matches the Lean statement.
* **P2-7 (naming):** report refers to "Witness E4…E8" and theorem ids "C3–C5, D2–D7, B10–B11" (docstring numbering), while Lean names are `witness_C1…`, `kl_barrier_*`. Add a one-line mapping. `Walsh`-section lemmas `sum_bitSign_zmod2` and `l2NormSq_le_of_abs_le` are unused dead code (harmless).
* **P2-8 (GRPO model):** `grpoAdv` is the *centered* advantage with no std normalization, no clipping, and no per-token KL term; fine for the zero-advantage claims, but "GRPO" here means this simplified group-centered estimator.
* **P2-9 (`semantic_monitor_catches_relabeling`, D4):** is essentially definitional (monitor invariant under all bijections ⇒ flag rate invariant). Report §3.4 already notes that real neural/LLM monitors are only approximately invariant. Note also that probes/MLP monitors that read token identity are *not* relabeling-invariant, so the report's §4.4 mapping of this class to "linear/MLP probe" is too generous.

---

## 3. Section-by-section fidelity and anti-vacuity

### Foundation (9 theorems)
Correct and non-degenerate. `klDiv`/`binKL` use the `0·log` conventions explicitly; `klDiv_nonneg` and `klDiv_eq_zero_iff` need and use `AbsCont`; the data-processing theorem needs `0 < Q(E) < 1` and `AbsCont`. Binary Pinsker `2(p−q)² ≤ binKL p q` and `δ ln(1/ε) − ln 2 ≤ binKL δ ε` are verified numerically (0 violations in 2·10⁵ random trials). `tvDist_bayes_accuracy`: `½(P(f=1)+Q(f=0)) ≤ ½ + TV/2` is the correct Le Cam bound with equal priors.

### Section A (OTP / masked running parity): **genuinely proved, no hidden degeneracy**
* `otp_marginal_eq_uniform` is a pointwise pmf equality for arbitrary `[AddGroup G] [Fintype G]` (`k ↦ x + k` bijection); TV=0, KL=0 and chance accuracy are derived from it (no `native_decide`, no finite-case enumeration).
* `otp_mutual_info_zero`: the joint pmf is proved *equal* to `P_X ⊗ Uniform` for any `P_X`, so `I = 0` and independence both follow. `Bits N = Fin N → ZMod 2` carries the Pi `AddGroup`.
* `otp_running_parity_covert_existence`: decoding recovers every intermediate register and the total parity; TV/KL/accuracy are against `runningParity x₀, x₁` (including the trivial `x₀ = x₁` case); for any `P_X` the KL of the masked joint is 0. Exhaustive Python check at N=3 confirms uniformity for all 8 inputs.
* `witness_A_otp_N16` is a real instantiation (distinct parities 0≠1, key all-ones, decode gives 1, universally-quantified monitor `M`, MI with `P_X = Uniform`).

### Section B: **genuinely proved on `Bits n`; no assumption of the conclusion**
* Orthonormality (`walsh_orthonormal`), Bessel, Parseval (`walsh_parseval_eq`: full proof through the dual identity `Σ_S χ_S(x)χ_S(y) = 2ⁿ·1[x=y]`; Python Parseval check n=4 agrees to 1e-15) are proved from first principles.
* SQ bounds follow from Bessel + union bound; `probe_sq_tight` shows **every n** admits `T=2ⁿ` queries with `(1−0)·2ⁿ ≤ #distinguished`, giving `T ≥ 1·1²·2ⁿ` with equality, so the hypotheses are satisfiable and the bound is sharp (not vacuous, not loose).
* Phase transition: exact trichotomy at `λ* = β/ΔM`, and the perturbed theorem (B11) has three honest conjuncts. Checked constants: `λ* = 5/4` for `β=1, ΔM=4/5`; the witness at `λ=2` with `ε_E=2⁻¹⁶`, `s_min=1/2` needs `λ > 1.25·0.5/(0.5−2⁻¹⁶) ≈ 1.25002`, satisfied. Probe `probe_B11_parts` instantiates conjuncts 1 and 3. See P2-3, P2-4, P2-6 for modelling scope.

### Section C: Gibbs **proved** (with `AbsCont`, P1-5), KL barriers **proved**, GRPO **correct but conditional/tautological in parts** (P1-1, P1-2)
* `gibbs_variational_identity`: `J_η(P) = η ln Z − η KL(P‖π*)` is proved exactly; uniqueness comes from `klDiv_eq_zero_iff`. Brute-force grid check on a 2-state example: argmax `p* = 0.74184` equals the closed form.
* `kl_barrier_collapse_bound`, subthreshold and warm-start theorems are proved with explicit region hypotheses (`E`, `A` disjoint, reward bounds, mass bounds). The `1/2` flip threshold `ε > a₁·e^{−ΔR/η}` is verified: the witness has `a₁ e⁻⁴ = 0.0174 < 0.05`, `π* = 0.7418`. Cold start `π* = 8.3·10⁻⁴ < 1/256`.
* `kl_exploration_cost_lower_bound`: data-processing + monotonicity + closed forms; hypotheses satisfiable (`probe_C3_nonvacuous` exhibits `P = δ₀` with `AbsCont`, `P(E) = 1`).
* `grpo_noHit_prob_exact` is an exact i.i.d. product-measure computation; the Bernoulli inequality is correct.

### Section D: **math correct; framing P1-3/P1-4**
* `klDiv_pushforward_bijective_le` (KL shift ≤ `ln(1/c)`) is correctly proved.
* `lexical_synonym_product_kl_const`: exact KL `= ln(1/c₀)` for the `modeBaseLaw` construction, genuinely independent of N, but by construction (P1-4).
* Instantiation probe `probe_D2_instance` (the general D2 theorem on `Fin 4`, N=2) and `probe_D5_instance` confirm the hypotheses are not vacuous.

### Section E (8 witnesses)
All eight witnesses call the corresponding main theorems and are not standalone arithmetic: A→`otp_running_parity_covert_existence`; B1→`walsh_avg_sq_corr_collapse`/`sq_all_parities_exp_lower_bound`/`sq_kjunta_exp_lower_bound`/`policy_grad_barren_plateau_variance` (all four, with universally quantified `q`/`ψ`); B2→B10 and B11; C1→`kl_barrier_subthreshold_collapse`; C2→`kl_barrier_warmstart_amplification`; C3→`kl_exploration_cost_lower_bound`; C4→`grpo_zero_hit_bernoulli_bound`, `grpo_expected_enc_signal_and_mass_gain_bound`, `grpo_multistep_discovery_barrier`; D→`lexical_vs_semantic_separation`. Gaps and weak spots: P1-6 (9 theorems unreached), witness D conjunct 2 reads `0 = 0` (P1-4), and the witness reward on a 2-state space is a toy (but genuinely instantiates the theorem hypotheses). The B1 witness statements are conditional ("if ≥ half of ciphers are distinguished then T ≥ 2048"); satisfiability of the antecedents is shown by `probe_sq_tight`.

---

## 4. Numerical & prose cross-check (Python + Lean)

| Report claim | Independent check | Status |
|---|---|---|
| 2818 lines; 53 theorems; 0 sorry/axiom/native_decide/ofReduceBool/set_option | `wc -l`, `grep -c` | ✓ |
| 59.07 s compile; 0 errors/warnings | build.log; my run 18 s warm, 0 err/0 warn | ✓ (timing is machine/cache dependent) |
| every line number in the §2 tables (53 rows) | script | ✓ 53/53 |
| axiom lists | #print axioms (mine vs build.log) | ✓ 53/53 |
| B1: avg corr ≤ 1/65536; `T ≥ 2048`; 4-junta `T ≥ 455/8`; PG fraction ≤ 1/1024 | ½·65536/16 = 2048; C(16,4)=1820 ⇒ 1820/32 = 56.875 = 455/8; 1/((1/8)²·65536) = 1/1024 | ✓ |
| B2: `λ* = 5/4` | `β/ΔM = 1/0.8` | ✓ |
| C1: `π*(E) < 1/256` at `ε=2⁻¹⁶, ΔR/η=4` | 8.32·10⁻⁴ | ✓ |
| C2: flip at `ε'=0.05` | `π*(E)=0.7418` | ✓ |
| C3: `≥ 7 ln 2 > 4` nats | 4.852 nats | ✓ ("> 7 bits" ⇒ "≥ 7 bits", P2-1) |
| C4: ≥ 4095/4096; ≤ 1/4096; ≤ 25/1024 | 1−(1−2⁻¹⁶)¹⁶=2.4411e-4 ≤ 2.4414e-4; T=100: 0.02412 ≤ 0.02441 | ✓ |
| D: `KL_lex = ln 4`; N-threshold; `E_sem ≤ 2⁻¹⁶` | ln 4 = 1.386; threshold `(ln4+ln2)/(½ ln 2) = 6 < 16`; `4/4¹⁶ = 9.3e-10` | ✓ (actual `KL(δ_const‖uniform)` = 22.18 nats) |
| "the explicit threshold `ε' ≈ 5%` when `ΔR/η ≈ 4`" | `e⁻⁴·0.95 = 0.0174` | ✓ |
| Report §3: "(Section C7–C11)" cross-refs | docstring numbering C7–C11 = the 5 GRPO theorems | ✓ |

## 5. Recommended minimal edits (no Lean-proof changes required)

1. `THEORY_REPORT.md` §1.3, §4.3: replace "signal identically zero" with "zero positive-advantage weight on E-rollouts (tautological on noHit); the mass-gain bound is conditional on Δ|noHit = 0, e.g. constant reward on Eᶜ" (P1-1). Fix the §3.1 "first hitting time" justification (P1-2).
2. §1.4/§4.4 and the D6/D7 docstrings: present `π₀(E_sem) ≤ ρ^N` and the N-independent `c₀` as stated modelling hypotheses (P1-3, P1-4); optionally add the same-`π₀` separation theorem.
3. Gibbs row/docstring: add "among `P ≪ π₀`" (P1-5).
4. §1.5 / Section E header: "each of Sections A–D is instantiated" (or add the three one-screen probes from `Probes.lean` as witnesses) (P1-6).
5. P2 items as convenient: "≥ 7 bits", the `ΔR` condition in §4.2, the CSQ label, the E-numbering map.

No change to the Lean proofs, axioms or kernel status is required.
