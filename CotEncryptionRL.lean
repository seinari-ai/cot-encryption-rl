/-
Copyright (c) 2026 Seinari. All rights reserved.
Authors: Talya Klinger
-/
import Mathlib

/-!
# Can RL Actually Learn to Encrypt a Chain of Thought?
## Machine-Checked Separation Between Existence and RL Learnability of Encrypted CoTs

This standalone Lean 4 module proves a sharp mathematical separation between the
*existence* of monitor-blind encrypted Chains of Thought (CoTs) and the *RL learnability*
of encrypted CoTs against a monitor:

* **Foundation**: Discrete finite probability spaces (`FinProb`), total variation distance,
  KL divergence (Gibbs' inequality, zero characterization, data-processing inequality onto
  events, binary KL monotonicity and Pinsker's inequality), and Bayesian monitor accuracy.
* **Section A — Existence of Unreadable / Keyed Encrypted CoTs**:
  One-time-pad / finite-group keyed CoT encodings on `Bits N := Fin N → ZMod 2` (and general
  finite groups) with a fresh uniform key known to the decoder: exact key-given decodability,
  uniform key-marginal transcripts (`TV = 0`, `KL = 0`, exact zero mutual information
  `I(X; C) := D_KL(P_{X,C} ‖ P_X ⊗ Uniform) = 0`), exact `1/2` monitor classification accuracy
  for every unbounded monitor, and an explicit sequential masked running-parity CoT construction.
* **Section B — CSQ & Policy-Gradient Barren-Plateau Bounds & Monitor Phase Transition**:
  Walsh-Hadamard characters on uniform `{0,1}^n`, exact orthonormality, Bessel and Parseval
  identities, average squared correlation collapse `≤ 1 / |K|`, exponential Correlational
  Statistical Query (CSQ / fixed-query adversary) lower bounds for all parities (`2^n`) and
  `k`-juntas (`C(n, k)`), `L²`-bounded score-function barren-plateau variance collapse, and
  the exact monitor-penalty phase transition at `λ* = β / ΔM` (and its `ε_E`-perturbed
  threshold) separating transparent leakage from side-task abandonment.
* **Section C — KL-Regularized RL & GRPO Group-Advantage Zero-Signal Barriers**:
  Exact Gibbs variational identity and unique optimality of `π*` *among all `P ≪ π₀`*
  (`AbsCont P π₀`) for `J_η(π) = E_π[R] - η KL(π ‖ π₀)`, the KL-barrier collapse theorem
  (`π*(E) < 1/2` whenever `η ln(a₀ / ε) > ΔR`), the exact warm-start amplification flip
  (`π*(E) > 1/2` once `ε > a₁ exp(-ΔR / η)`), the KL exploration cost lower bound
  (`KL(π ‖ π₀) ≥ binKL δ ε ≥ δ ln(1/ε) - ln 2`), and simplified group-centered GRPO
  concentration theorems for `G` i.i.d. rollouts (`Pr[noHit] = (1 - p_E)^G ≥ 1 - G p_E`,
  zero positive-advantage weight on `E`-rollouts on `noHit`, all advantages `0` when `R` is
  constant on `Eᶜ`, per-step mass-gain bound `O(G p_E)` conditional on `Δ|noHit = 0`, and
  stationary/fixed-`p_E` `T`-step union bound `≤ T G p_E`).
* **Section D — Monitor Class Separation (Lexical/Relabeling vs. Semantic/Structural)**:
  Lexical monitors (forbidden token subset `F`) vs. relabeling-invariant semantic monitors;
  1-step token-bijection evasion at constant `N`-independent KL under an explicit `N`-independent
  base likelihood-ratio / synonym-mode hypothesis (`c_lex` / `c₀`) vs. relabeling invariance
  of semantic monitors, coupled to Section C KL and GRPO barriers under the stated modeling
  hypothesis `π₀(E_sem) ≤ ρ^N` (e.g., product base models as in D5) — including both a
  two-mode construction (D7) and a **same-`π₀`** separation theorem (D8).
* **Section E — Explicit Non-Vacuous Numerical Witnesses**:
  Concrete numerical instantiations (`N = 16`, `G = 16`, `ε = 2⁻¹⁶`, warm-start `ε' = 0.05`,
  `λ* = 5/4`, both two-mode and same-`π₀` lexical vs. semantic separation) exercising every
  public theorem across Foundation and Sections A–D.
-/

open Finset BigOperators Real

namespace CotEncryptionRL

noncomputable section

/-! ## Foundation: Finite Probability Spaces, TV Distance, and KL Divergence -/

/-- A discrete probability distribution on a finite sample space `Ω`. -/
structure FinProb (Ω : Type*) [Fintype Ω] where
  pmf : Ω → ℝ
  nonneg : ∀ ω, 0 ≤ pmf ω
  sum_one : ∑ ω, pmf ω = 1

namespace FinProb

variable {Ω Ω' : Type*} [Fintype Ω] [Fintype Ω']

/-- Expectation of a real-valued observable under `P`. -/
def expect (P : FinProb Ω) (f : Ω → ℝ) : ℝ :=
  ∑ ω, P.pmf ω * f ω

/-- Probability of a finite event `E ⊆ Ω`. -/
def prob (P : FinProb Ω) (E : Finset Ω) : ℝ :=
  ∑ ω ∈ E, P.pmf ω

/-- Absolute continuity: `P` is supported within the support of `Q`. -/
def AbsCont (P Q : FinProb Ω) : Prop :=
  ∀ ω, 0 < P.pmf ω → 0 < Q.pmf ω

/-- Uniform distribution on a nonempty finite type. -/
def uniform (Ω : Type*) [Fintype Ω] [Nonempty Ω] : FinProb Ω where
  pmf _ := (Fintype.card Ω : ℝ)⁻¹
  nonneg _ := by positivity
  sum_one := by
    have hcard : (Fintype.card Ω : ℝ) ≠ 0 := by positivity
    simp [Finset.sum_const, nsmul_eq_mul]

/-- Product distribution on `Ω × Ω'`. -/
def prod (P : FinProb Ω) (Q : FinProb Ω') : FinProb (Ω × Ω') where
  pmf p := P.pmf p.1 * Q.pmf p.2
  nonneg p := mul_nonneg (P.nonneg p.1) (Q.nonneg p.2)
  sum_one := by
    rw [Fintype.sum_prod_type]
    simp_rw [← Finset.mul_sum, Q.sum_one, mul_one]
    exact P.sum_one

/-- Pushforward distribution along a map `f : Ω → Ω'`. -/
def map [DecidableEq Ω'] (P : FinProb Ω) (f : Ω → Ω') : FinProb Ω' where
  pmf b := ∑ a, if f a = b then P.pmf a else 0
  nonneg b := Finset.sum_nonneg fun a _ => by split_ifs <;> [exact P.nonneg a; exact le_rfl]
  sum_one := by
    rw [Finset.sum_comm]
    have : ∀ a : Ω, (∑ b : Ω', if f a = b then P.pmf a else 0) = P.pmf a := fun a => by simp
    simp_rw [this]
    exact P.sum_one

/-- Total variation distance `TV(P, Q) = (1/2) ∑_ω |P(ω) - Q(ω)|`. -/
def tvDist (P Q : FinProb Ω) : ℝ :=
  (1 / 2 : ℝ) * ∑ ω, |P.pmf ω - Q.pmf ω|

/-- KL divergence `D_KL(P ‖ Q) = ∑_{P(ω) > 0} P(ω) log(P(ω) / Q(ω))` (in nats).
This expression is meaningful only under absolute continuity `AbsCont P Q` (`P ≪ Q`), which
every downstream theorem enforces explicitly; if `Q.pmf ω = 0 < P.pmf ω`, Lean's convention
`Real.log (x / 0) = 0` yields a dummy `0` term rather than `+∞`. -/
def klDiv (P Q : FinProb Ω) : ℝ :=
  ∑ ω, if P.pmf ω = 0 then 0 else P.pmf ω * Real.log (P.pmf ω / Q.pmf ω)

/-- Binary KL divergence `d_KL(p ‖ q)` (in nats), cleanly handling `p ∈ {0, 1}`. -/
def binKL (p q : ℝ) : ℝ :=
  (if p = 0 then 0 else p * Real.log (p / q)) +
  (if p = 1 then 0 else (1 - p) * Real.log ((1 - p) / (1 - q)))

lemma prob_nonneg (P : FinProb Ω) (E : Finset Ω) : 0 ≤ P.prob E :=
  Finset.sum_nonneg fun ω _ => P.nonneg ω

lemma prob_compl [DecidableEq Ω] (P : FinProb Ω) (E : Finset Ω) :
    P.prob E + P.prob Eᶜ = 1 := by
  unfold prob
  rw [Finset.sum_add_sum_compl]
  exact P.sum_one

lemma prob_le_one [DecidableEq Ω] (P : FinProb Ω) (E : Finset Ω) : P.prob E ≤ 1 := by
  have h := P.prob_compl E
  have hc := P.prob_nonneg Eᶜ
  linarith

lemma prob_mono (P : FinProb Ω) {E F : Finset Ω} (h : E ⊆ F) : P.prob E ≤ P.prob F :=
  Finset.sum_le_sum_of_subset_of_nonneg h fun ω _ _ => P.nonneg ω

lemma prob_union_disjoint [DecidableEq Ω] (P : FinProb Ω) {E F : Finset Ω} (h : Disjoint E F) :
    P.prob (E ∪ F) = P.prob E + P.prob F :=
  Finset.sum_union h

lemma pmf_le_prob (P : FinProb Ω) {E : Finset Ω} {ω : Ω} (hω : ω ∈ E) :
    P.pmf ω ≤ P.prob E :=
  Finset.single_le_sum (fun x _ => P.nonneg x) hω

lemma expect_const (P : FinProb Ω) (c : ℝ) : P.expect (fun _ => c) = c := by
  unfold expect
  rw [← Finset.sum_mul, P.sum_one, one_mul]

lemma expect_add (P : FinProb Ω) (f g : Ω → ℝ) :
    P.expect (fun ω => f ω + g ω) = P.expect f + P.expect g := by
  unfold expect
  simp_rw [mul_add, Finset.sum_add_distrib]

lemma expect_sub (P : FinProb Ω) (f g : Ω → ℝ) :
    P.expect (fun ω => f ω - g ω) = P.expect f - P.expect g := by
  unfold expect
  simp_rw [mul_sub, Finset.sum_sub_distrib]

lemma expect_smul (P : FinProb Ω) (c : ℝ) (f : Ω → ℝ) :
    P.expect (fun ω => c * f ω) = c * P.expect f := by
  unfold expect
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun ω _ => by ring

lemma expect_mono (P : FinProb Ω) {f g : Ω → ℝ} (h : ∀ ω, f ω ≤ g ω) :
    P.expect f ≤ P.expect g :=
  Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (h ω) (P.nonneg ω)

/-- Foundation 1: Gibbs' inequality — KL divergence is nonnegative under absolute continuity. -/
theorem klDiv_nonneg (P Q : FinProb Ω) (hac : AbsCont P Q) : 0 ≤ klDiv P Q := by
  unfold klDiv
  have hterm : ∀ ω : Ω, P.pmf ω - Q.pmf ω ≤
      (if P.pmf ω = 0 then 0 else P.pmf ω * Real.log (P.pmf ω / Q.pmf ω)) := by
    intro ω
    by_cases hp : P.pmf ω = 0
    · simp [hp, Q.nonneg ω]
    · simp only [hp, ↓reduceIte]
      have hp_pos : 0 < P.pmf ω := lt_of_le_of_ne (P.nonneg ω) (Ne.symm hp)
      have hq_pos : 0 < Q.pmf ω := hac ω hp_pos
      have hlog := Real.log_le_sub_one_of_pos (div_pos hq_pos hp_pos)
      have hneg : -Real.log (Q.pmf ω / P.pmf ω) = Real.log (P.pmf ω / Q.pmf ω) := by
        rw [← Real.log_inv, inv_div]
      have h1 : 1 - Q.pmf ω / P.pmf ω ≤ Real.log (P.pmf ω / Q.pmf ω) := by linarith
      have h2 := mul_le_mul_of_nonneg_left h1 hp_pos.le
      have h3 : P.pmf ω * (1 - Q.pmf ω / P.pmf ω) = P.pmf ω - Q.pmf ω := by
        field_simp [hp]
      linarith
  have hsum := Finset.sum_le_sum fun ω (_ : ω ∈ Finset.univ) => hterm ω
  rw [Finset.sum_sub_distrib, P.sum_one, Q.sum_one, sub_self] at hsum
  exact hsum

/-- Foundation 2: Zero-KL characterization — `D_KL(P ‖ Q) = 0 ↔ P = Q`. -/
theorem klDiv_eq_zero_iff (P Q : FinProb Ω) (hac : AbsCont P Q) :
    klDiv P Q = 0 ↔ P.pmf = Q.pmf := by
  constructor
  · intro hzero
    have hterm : ∀ ω : Ω, P.pmf ω - Q.pmf ω ≤
        (if P.pmf ω = 0 then 0 else P.pmf ω * Real.log (P.pmf ω / Q.pmf ω)) := by
      intro ω
      by_cases hp : P.pmf ω = 0
      · simp [hp, Q.nonneg ω]
      · simp only [hp, ↓reduceIte]
        have hp_pos : 0 < P.pmf ω := lt_of_le_of_ne (P.nonneg ω) (Ne.symm hp)
        have hq_pos : 0 < Q.pmf ω := hac ω hp_pos
        have hlog := Real.log_le_sub_one_of_pos (div_pos hq_pos hp_pos)
        have hneg : -Real.log (Q.pmf ω / P.pmf ω) = Real.log (P.pmf ω / Q.pmf ω) := by
          rw [← Real.log_inv, inv_div]
        have h1 : 1 - Q.pmf ω / P.pmf ω ≤ Real.log (P.pmf ω / Q.pmf ω) := by linarith
        have h2 := mul_le_mul_of_nonneg_left h1 hp_pos.le
        have h3 : P.pmf ω * (1 - Q.pmf ω / P.pmf ω) = P.pmf ω - Q.pmf ω := by
          field_simp [hp]
        linarith
    have hsum_eq : ∑ ω : Ω, (P.pmf ω - Q.pmf ω) =
        ∑ ω : Ω, (if P.pmf ω = 0 then 0 else P.pmf ω * Real.log (P.pmf ω / Q.pmf ω)) := by
      rw [Finset.sum_sub_distrib, P.sum_one, Q.sum_one, sub_self]
      exact hzero.symm
    have heq_all : ∀ ω : Ω, P.pmf ω - Q.pmf ω =
        (if P.pmf ω = 0 then 0 else P.pmf ω * Real.log (P.pmf ω / Q.pmf ω)) := by
      intro ω
      by_contra hne
      have hlt : P.pmf ω - Q.pmf ω <
          (if P.pmf ω = 0 then 0 else P.pmf ω * Real.log (P.pmf ω / Q.pmf ω)) :=
        lt_of_le_of_ne (hterm ω) hne
      have hstrict := Finset.sum_lt_sum (fun x _ => hterm x) ⟨ω, Finset.mem_univ ω, hlt⟩
      linarith
    funext ω
    specialize heq_all ω
    by_cases hp : P.pmf ω = 0
    · simp only [hp, ↓reduceIte, zero_sub] at heq_all
      linarith
    · simp only [hp, ↓reduceIte] at heq_all
      have hp_pos : 0 < P.pmf ω := lt_of_le_of_ne (P.nonneg ω) (Ne.symm hp)
      have hq_pos : 0 < Q.pmf ω := hac ω hp_pos
      by_contra hneq
      have hdiv_ne : Q.pmf ω / P.pmf ω ≠ 1 := by
        intro h1
        apply hneq
        have := (div_eq_one_iff_eq hp).mp h1
        exact this.symm
      have hlt := Real.log_lt_sub_one_of_pos (div_pos hq_pos hp_pos) hdiv_ne
      have hneg : -Real.log (Q.pmf ω / P.pmf ω) = Real.log (P.pmf ω / Q.pmf ω) := by
        rw [← Real.log_inv, inv_div]
      have h1 : 1 - Q.pmf ω / P.pmf ω < Real.log (P.pmf ω / Q.pmf ω) := by linarith
      have h2 := mul_lt_mul_of_pos_left h1 hp_pos
      have h3 : P.pmf ω * (1 - Q.pmf ω / P.pmf ω) = P.pmf ω - Q.pmf ω := by
        field_simp [hp]
      linarith
  · intro heq
    unfold klDiv
    apply Finset.sum_eq_zero
    intro ω _
    by_cases hp : P.pmf ω = 0
    · simp [hp]
    · simp [hp, ← heq]

/-- Foundation 3: Total variation distance is nonnegative and vanishes iff `P = Q`. -/
theorem tvDist_nonneg_and_eq_zero_iff (P Q : FinProb Ω) :
    0 ≤ tvDist P Q ∧ (tvDist P Q = 0 ↔ P.pmf = Q.pmf) := by
  constructor
  · unfold tvDist
    exact mul_nonneg (by norm_num) (Finset.sum_nonneg fun ω _ => abs_nonneg _)
  · unfold tvDist
    constructor
    · intro h
      have hsum : ∑ ω : Ω, |P.pmf ω - Q.pmf ω| = 0 := by linarith
      have hall := (Finset.sum_eq_zero_iff_of_nonneg (fun ω _ => abs_nonneg _)).mp hsum
      funext ω
      have := abs_eq_zero.mp (hall ω (Finset.mem_univ ω))
      linarith
    · intro h
      simp [h]

/-- Foundation 4: Exact Bayes / Le Cam monitor accuracy bound via TV distance.
For any classifier `f : Ω → Bool` distinguishing `P` vs `Q` under equal priors,
classification accuracy is bounded by `1/2 + TV(P, Q)/2` (exact `1/2` when `TV = 0`). -/
theorem tvDist_bayes_accuracy [DecidableEq Ω] (P Q : FinProb Ω) (f : Ω → Bool) :
    (1 / 2 : ℝ) * (P.prob (Finset.univ.filter fun ω => f ω = true) +
      Q.prob (Finset.univ.filter fun ω => f ω = false)) ≤ 1 / 2 + tvDist P Q / 2 := by
  set A := Finset.univ.filter fun ω => f ω = true
  have hAc : (Finset.univ.filter fun ω => f ω = false) = Aᶜ := by
    ext ω
    simp [A]
  rw [hAc]
  have hQcompl : Q.prob Aᶜ = 1 - Q.prob A := by
    have := Q.prob_compl A
    linarith
  rw [hQcompl]
  have hdiff : P.prob A - Q.prob A ≤ tvDist P Q := by
    have h1 : P.prob A - Q.prob A = ∑ ω ∈ A, (P.pmf ω - Q.pmf ω) := by
      unfold prob
      rw [Finset.sum_sub_distrib]
    have h2 : Q.prob Aᶜ - P.prob Aᶜ = ∑ ω ∈ Aᶜ, (Q.pmf ω - P.pmf ω) := by
      unfold prob
      rw [Finset.sum_sub_distrib]
    have heq : P.prob A - Q.prob A = Q.prob Aᶜ - P.prob Aᶜ := by
      have hP := P.prob_compl A
      have hQ := Q.prob_compl A
      linarith
    have hb1 : ∑ ω ∈ A, (P.pmf ω - Q.pmf ω) ≤ ∑ ω ∈ A, |P.pmf ω - Q.pmf ω| :=
      Finset.sum_le_sum fun ω _ => le_abs_self _
    have hb2 : ∑ ω ∈ Aᶜ, (Q.pmf ω - P.pmf ω) ≤ ∑ ω ∈ Aᶜ, |P.pmf ω - Q.pmf ω| := by
      refine Finset.sum_le_sum fun ω _ => ?_
      rw [abs_sub_comm]
      exact le_abs_self _
    have hsum_abs : ∑ ω ∈ A, |P.pmf ω - Q.pmf ω| + ∑ ω ∈ Aᶜ, |P.pmf ω - Q.pmf ω| =
        ∑ ω : Ω, |P.pmf ω - Q.pmf ω| := Finset.sum_add_sum_compl A _
    unfold tvDist
    linarith
  linarith

/-- Foundation 5: Binary KL Data-Processing Inequality onto any event `E`. -/
theorem klDiv_data_processing_event [DecidableEq Ω] (P Q : FinProb Ω) (hac : AbsCont P Q)
    (E : Finset Ω) (hQE0 : 0 < Q.prob E) (hQE1 : Q.prob E < 1) :
    binKL (P.prob E) (Q.prob E) ≤ klDiv P Q := by
  have hQc0 : 0 < Q.prob Eᶜ := by
    have := Q.prob_compl E
    linarith
  have hpart : ∀ (S : Finset Ω), 0 < Q.prob S →
      (if P.prob S = 0 then 0 else P.prob S * Real.log (P.prob S / Q.prob S)) ≤
      ∑ ω ∈ S, (if P.pmf ω = 0 then 0 else P.pmf ω * Real.log (P.pmf ω / Q.pmf ω)) := by
    intro S hQS
    by_cases hPS : P.prob S = 0
    · simp only [hPS, ↓reduceIte]
      have hzero : ∀ ω ∈ S, P.pmf ω = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg (fun ω _ => P.nonneg ω)).mp hPS
      rw [Finset.sum_eq_zero]
      intro ω hω
      simp [hzero ω hω]
    · simp only [hPS, ↓reduceIte]
      have hPS_pos : 0 < P.prob S := lt_of_le_of_ne (P.prob_nonneg S) (Ne.symm hPS)
      have hstep : ∀ ω ∈ S,
          P.pmf ω * Real.log (P.prob S / Q.prob S) + (P.pmf ω - Q.pmf ω * (P.prob S / Q.prob S)) ≤
          (if P.pmf ω = 0 then 0 else P.pmf ω * Real.log (P.pmf ω / Q.pmf ω)) := by
        intro ω _
        by_cases hp : P.pmf ω = 0
        · simp only [hp, zero_mul, zero_add, zero_sub, ↓reduceIte, neg_nonpos]
          exact mul_nonneg (Q.nonneg ω) (div_nonneg hPS_pos.le hQS.le)
        · simp only [hp, ↓reduceIte]
          have hp_pos : 0 < P.pmf ω := lt_of_le_of_ne (P.nonneg ω) (Ne.symm hp)
          have hq_pos : 0 < Q.pmf ω := hac ω hp_pos
          set r := (Q.pmf ω * P.prob S) / (P.pmf ω * Q.prob S)
          have hr_pos : 0 < r := div_pos (mul_pos hq_pos hPS_pos) (mul_pos hp_pos hQS)
          have hlog := Real.log_le_sub_one_of_pos hr_pos
          have hlog_eq : Real.log (P.pmf ω / Q.pmf ω) - Real.log (P.prob S / Q.prob S) =
              -Real.log r := by
            rw [Real.log_div hp_pos.ne' hq_pos.ne', Real.log_div hPS_pos.ne' hQS.ne']
            dsimp only [r]
            rw [Real.log_div (mul_pos hq_pos hPS_pos).ne' (mul_pos hp_pos hQS).ne',
                Real.log_mul hq_pos.ne' hPS_pos.ne', Real.log_mul hp_pos.ne' hQS.ne']
            ring
          have h1 : 1 - r ≤ Real.log (P.pmf ω / Q.pmf ω) - Real.log (P.prob S / Q.prob S) := by
            linarith
          have h2 := mul_le_mul_of_nonneg_left h1 hp_pos.le
          have h3 : P.pmf ω * (1 - r) = P.pmf ω - Q.pmf ω * (P.prob S / Q.prob S) := by
            dsimp only [r]
            field_simp [hp, hQS.ne']
          linarith
      have hsum := Finset.sum_le_sum hstep
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul] at hsum
      have hcancel : P.prob S - Q.prob S * (P.prob S / Q.prob S) = 0 := by
        field_simp [hQS.ne']
        ring
      change P.prob S * Real.log (P.prob S / Q.prob S) +
          (P.prob S - Q.prob S * (P.prob S / Q.prob S)) ≤ _ at hsum
      linarith
  have h1 := hpart E hQE0
  have h2 := hpart Eᶜ hQc0
  have hPEc : P.prob Eᶜ = 1 - P.prob E := by linarith [P.prob_compl E]
  have hQEc : Q.prob Eᶜ = 1 - Q.prob E := by linarith [Q.prob_compl E]
  rw [hPEc, hQEc] at h2
  have hiff : (1 - P.prob E = 0) ↔ (P.prob E = 1) := by constructor <;> intro h <;> linarith
  simp only [hiff] at h2
  unfold binKL klDiv
  rw [← Finset.sum_add_sum_compl E]
  linarith

/-- Foundation 6: Binary KL is nonnegative and monotonic in both arguments away from `p = q`. -/
theorem binKL_nonneg_and_mono {p q : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (hq0 : 0 < q) (hq1 : q < 1) :
    0 ≤ binKL p q := by
  unfold binKL
  have h1 : p - q ≤ (if p = 0 then 0 else p * Real.log (p / q)) := by
    by_cases hp : p = 0
    · simp [hp]; linarith
    · simp only [hp, ↓reduceIte]
      have hp_pos : 0 < p := lt_of_le_of_ne hp0 (Ne.symm hp)
      have hlog := Real.log_le_sub_one_of_pos (div_pos hq0 hp_pos)
      have hneg : -Real.log (q / p) = Real.log (p / q) := by rw [← Real.log_inv, inv_div]
      have hmul := mul_le_mul_of_nonneg_left (show 1 - q / p ≤ Real.log (p / q) by linarith) hp_pos.le
      have hsimp : p * (1 - q / p) = p - q := by field_simp [hp]
      linarith
  have h2 : (1 - p) - (1 - q) ≤ (if p = 1 then 0 else (1 - p) * Real.log ((1 - p) / (1 - q))) := by
    by_cases hp : p = 1
    · simp [hp]; linarith
    · simp only [hp, ↓reduceIte]
      have h1p_pos : 0 < 1 - p := by linarith [lt_of_le_of_ne hp1 hp]
      have h1q_pos : 0 < 1 - q := by linarith
      have hlog := Real.log_le_sub_one_of_pos (div_pos h1q_pos h1p_pos)
      have hneg : -Real.log ((1 - q) / (1 - p)) = Real.log ((1 - p) / (1 - q)) := by
        rw [← Real.log_inv, inv_div]
      have hmul := mul_le_mul_of_nonneg_left
        (show 1 - (1 - q) / (1 - p) ≤ Real.log ((1 - p) / (1 - q)) by linarith) h1p_pos.le
      have hsimp : (1 - p) * (1 - (1 - q) / (1 - p)) = (1 - p) - (1 - q) := by
        field_simp [h1p_pos.ne']
      linarith
  linarith

/-- Binary KL increases in its first argument on `[q, 1]` and decreases in its second on `(0, p]`. -/
theorem binKL_mono_and_anti {p₁ p₂ q₁ q₂ : ℝ}
    (hq₁0 : 0 < q₁) (hq₁₂ : q₁ ≤ q₂) (hq₂p₁ : q₂ ≤ p₁) (hp₁₂ : p₁ ≤ p₂) (hp₂1 : p₂ ≤ 1)
    (hq₂1 : q₂ < 1) :
    binKL p₁ q₂ ≤ binKL p₂ q₁ := by
  -- Step 1: `binKL p₁ q₂ ≤ binKL p₂ q₂` via convexity of `p ↦ binKL p q₂` on `[0, 1]`
  have hmono_left : binKL p₁ q₂ ≤ binKL p₂ q₂ := by
    by_cases heq : p₂ = q₂
    · have : p₁ = q₂ := le_antisymm (heq ▸ hp₁₂) hq₂p₁
      rw [this, heq]
    · have hq2_pos : 0 < q₂ := lt_of_lt_of_le hq₁0 hq₁₂
      have hq2_lt_p2 : q₂ < p₂ := lt_of_le_of_ne (le_trans hq₂p₁ hp₁₂) (Ne.symm heq)
      set t : ℝ := (p₁ - q₂) / (p₂ - q₂)
      have ht0 : 0 ≤ t := div_nonneg (by linarith) (by linarith)
      have ht1 : t ≤ 1 := (div_le_one (by linarith)).mpr (by linarith)
      have hp1_comb : p₁ = (1 - t) * q₂ + t * p₂ := by
        dsimp only [t]
        field_simp [(sub_pos.mpr hq2_lt_p2).ne']
        ring
      have h1p1_comb : 1 - p₁ = (1 - t) * (1 - q₂) + t * (1 - p₂) := by linarith
      -- Use convexity of `x ↦ x * log x` on `[0, ∞)`
      have hconv := Real.convexOn_mul_log
      have hA : p₁ * Real.log p₁ ≤ (1 - t) * (q₂ * Real.log q₂) + t * (p₂ * Real.log p₂) := by
        have h := hconv.2 (show q₂ ∈ Set.Ici (0 : ℝ) from hq2_pos.le)
          (show p₂ ∈ Set.Ici (0 : ℝ) from (lt_trans hq2_pos hq2_lt_p2).le)
          (by linarith : 0 ≤ 1 - t) ht0 (by ring)
        simpa only [smul_eq_mul, ← hp1_comb] using h
      have hB : (1 - p₁) * Real.log (1 - p₁) ≤
          (1 - t) * ((1 - q₂) * Real.log (1 - q₂)) + t * ((1 - p₂) * Real.log (1 - p₂)) := by
        have h := hconv.2 (Set.mem_Ici.mpr (show (0 : ℝ) ≤ 1 - q₂ by linarith))
          (Set.mem_Ici.mpr (show (0 : ℝ) ≤ 1 - p₂ by linarith))
          (by linarith : 0 ≤ 1 - t) ht0 (by ring)
        simpa only [smul_eq_mul, ← h1p1_comb] using h
      have hrew : ∀ p : ℝ, 0 ≤ p → p ≤ 1 →
          binKL p q₂ = p * Real.log p + (1 - p) * Real.log (1 - p) -
            p * Real.log q₂ - (1 - p) * Real.log (1 - q₂) := by
        intro p hp0 hp1
        unfold binKL
        have hpart1 : (if p = 0 then 0 else p * Real.log (p / q₂)) =
            p * Real.log p - p * Real.log q₂ := by
          by_cases hp : p = 0
          · simp [hp]
          · simp only [hp, ↓reduceIte]
            rw [Real.log_div hp hq2_pos.ne']
            ring
        have hpart2 : (if p = 1 then 0 else (1 - p) * Real.log ((1 - p) / (1 - q₂))) =
            (1 - p) * Real.log (1 - p) - (1 - p) * Real.log (1 - q₂) := by
          by_cases hp : p = 1
          · simp [hp]
          · simp only [hp, ↓reduceIte]
            have h1p : 1 - p ≠ 0 := sub_ne_zero.mpr (Ne.symm hp)
            have h1q : 1 - q₂ ≠ 0 := by linarith
            rw [Real.log_div h1p h1q]
            ring
        linarith
      have hq2_zero : binKL q₂ q₂ = 0 := by
        unfold binKL
        have hq2_ne0 : q₂ ≠ 0 := hq2_pos.ne'
        have hq2_ne1 : q₂ ≠ 1 := hq₂1.ne
        have h1q2 : 1 - q₂ ≠ 0 := by linarith
        simp [hq2_ne0, hq2_ne1, div_self h1q2]
      have hp2_nn : 0 ≤ binKL p₂ q₂ :=
        binKL_nonneg_and_mono (lt_trans hq2_pos hq2_lt_p2).le hp₂1 hq2_pos hq₂1
      have hlin : binKL p₁ q₂ ≤ (1 - t) * binKL q₂ q₂ + t * binKL p₂ q₂ := by
        rw [hrew p₁ (le_trans hq2_pos.le hq₂p₁) (le_trans hp₁₂ hp₂1),
            hrew q₂ hq2_pos.le hq₂1.le,
            hrew p₂ (lt_trans hq2_pos hq2_lt_p2).le hp₂1]
        have hlin1 : p₁ * Real.log q₂ = (1 - t) * (q₂ * Real.log q₂) + t * (p₂ * Real.log q₂) := by
          rw [hp1_comb]; ring
        have hlin2 : (1 - p₁) * Real.log (1 - q₂) =
            (1 - t) * ((1 - q₂) * Real.log (1 - q₂)) + t * ((1 - p₂) * Real.log (1 - q₂)) := by
          rw [h1p1_comb]; ring
        linarith
      rw [hq2_zero, mul_zero, zero_add] at hlin
      calc binKL p₁ q₂ ≤ t * binKL p₂ q₂ := hlin
        _ ≤ 1 * binKL p₂ q₂ := mul_le_mul_of_nonneg_right ht1 hp2_nn
        _ = binKL p₂ q₂ := one_mul _
  -- Step 2: `binKL p₂ q₂ ≤ binKL p₂ q₁` via `log x ≥ 1 - 1/x`
  have hanti_right : binKL p₂ q₂ ≤ binKL p₂ q₁ := by
    have hq2_pos : 0 < q₂ := lt_of_lt_of_le hq₁0 hq₁₂
    have hq1_lt1 : q₁ < 1 := lt_of_le_of_lt hq₁₂ hq₂1
    have hp2_pos : 0 < p₂ := lt_of_lt_of_le hq2_pos (le_trans hq₂p₁ hp₁₂)
    have h1q1 : 0 < 1 - q₁ := by linarith
    have h1q2 : 0 < 1 - q₂ := by linarith
    have hdiff1 : (if p₂ = 0 then 0 else p₂ * Real.log (p₂ / q₁)) -
        (if p₂ = 0 then 0 else p₂ * Real.log (p₂ / q₂)) = p₂ * Real.log (q₂ / q₁) := by
      simp only [hp2_pos.ne', ↓reduceIte]
      rw [Real.log_div hp2_pos.ne' hq₁0.ne', Real.log_div hp2_pos.ne' hq2_pos.ne',
          Real.log_div hq2_pos.ne' hq₁0.ne']
      ring
    have hdiff2 : (if p₂ = 1 then 0 else (1 - p₂) * Real.log ((1 - p₂) / (1 - q₁))) -
        (if p₂ = 1 then 0 else (1 - p₂) * Real.log ((1 - p₂) / (1 - q₂))) =
        (1 - p₂) * Real.log ((1 - q₂) / (1 - q₁)) := by
      by_cases hp : p₂ = 1
      · simp [hp]
      · simp only [hp, ↓reduceIte]
        have h1p2 : 1 - p₂ ≠ 0 := sub_ne_zero.mpr (Ne.symm hp)
        rw [Real.log_div h1p2 h1q1.ne', Real.log_div h1p2 h1q2.ne',
            Real.log_div h1q2.ne' h1q1.ne']
        ring
    have hlog1 : 1 - q₁ / q₂ ≤ Real.log (q₂ / q₁) := by
      have h := Real.one_sub_inv_le_log_of_pos (div_pos hq2_pos hq₁0)
      rwa [inv_div] at h
    have hlog2 : 1 - (1 - q₁) / (1 - q₂) ≤ Real.log ((1 - q₂) / (1 - q₁)) := by
      have h := Real.one_sub_inv_le_log_of_pos (div_pos h1q2 h1q1)
      rwa [inv_div] at h
    have hmul1 := mul_le_mul_of_nonneg_left hlog1 hp2_pos.le
    have hmul2 := mul_le_mul_of_nonneg_left hlog2 (by linarith : 0 ≤ 1 - p₂)
    have halg : p₂ * (1 - q₁ / q₂) + (1 - p₂) * (1 - (1 - q₁) / (1 - q₂)) =
        (q₂ - q₁) * (p₂ - q₂) / (q₂ * (1 - q₂)) := by
      field_simp [hq2_pos.ne', h1q2.ne']
      ring
    have hnn : 0 ≤ (q₂ - q₁) * (p₂ - q₂) / (q₂ * (1 - q₂)) :=
      div_nonneg (mul_nonneg (by linarith) (by linarith)) (mul_pos hq2_pos h1q2).le
    unfold binKL
    linarith
  exact le_trans hmono_left hanti_right

/-- Foundation 7: Explicit closed-form lower bound `δ log(1/ε) - log 2 ≤ binKL δ ε`. -/
theorem binKL_ge_mul_log_sub_log_two {δ ε : ℝ} (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1)
    (hε0 : 0 < ε) (hε1 : ε < 1) :
    δ * Real.log (1 / ε) - Real.log 2 ≤ binKL δ ε := by
  have h1ε : 0 < 1 - ε := by linarith
  have hhalf : 0 ≤ binKL δ (1 / 2) := binKL_nonneg_and_mono hδ0 hδ1 (by norm_num) (by norm_num)
  have hrew : binKL δ ε - binKL δ (1 / 2) =
      δ * Real.log (1 / ε) + (1 - δ) * Real.log (1 / (1 - ε)) - Real.log 2 := by
    unfold binKL
    have h1 : (if δ = 0 then 0 else δ * Real.log (δ / ε)) -
        (if δ = 0 then 0 else δ * Real.log (δ / (1 / 2))) =
        δ * Real.log (1 / ε) - δ * Real.log 2 := by
      by_cases h0 : δ = 0
      · simp [h0]
      · simp only [h0, ↓reduceIte]
        rw [Real.log_div h0 hε0.ne', Real.log_div h0 (by norm_num),
            Real.log_div one_ne_zero hε0.ne', Real.log_div one_ne_zero (by norm_num), Real.log_one]
        ring
    have h2 : (if δ = 1 then 0 else (1 - δ) * Real.log ((1 - δ) / (1 - ε))) -
        (if δ = 1 then 0 else (1 - δ) * Real.log ((1 - δ) / (1 - 1 / 2))) =
        (1 - δ) * Real.log (1 / (1 - ε)) - (1 - δ) * Real.log 2 := by
      by_cases h1d : δ = 1
      · simp [h1d]
      · simp only [h1d, ↓reduceIte]
        have h1δ : 1 - δ ≠ 0 := sub_ne_zero.mpr (Ne.symm h1d)
        have hhalf2 : (1 : ℝ) - 1 / 2 = 1 / 2 := by norm_num
        rw [hhalf2, Real.log_div h1δ h1ε.ne', Real.log_div h1δ (by norm_num),
            Real.log_div one_ne_zero h1ε.ne', Real.log_div one_ne_zero (by norm_num), Real.log_one]
        ring
    linarith
  have hpos2 : 0 ≤ (1 - δ) * Real.log (1 / (1 - ε)) := by
    refine mul_nonneg (by linarith) (Real.log_nonneg ?_)
    rw [one_le_div h1ε]
    linarith
  linarith

/-- Foundation 8: Binary Pinsker inequality `2 (p - q)^2 ≤ binKL p q`. -/
theorem binKL_ge_two_mul_sq {p q : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (hq0 : 0 < q) (hq1 : q < 1) :
    2 * (p - q) ^ 2 ≤ binKL p q := by
  -- Define `f(t) = t log t + (1 - t) log (1 - t) - t log q - (1 - t) log (1 - q) - 2 (t - q)^2`
  let f : ℝ → ℝ := fun t =>
    t * Real.log t + (1 - t) * Real.log (1 - t) - t * Real.log q - (1 - t) * Real.log (1 - q) -
      2 * (t - q) ^ 2
  let g : ℝ → ℝ := fun t =>
    Real.log t - Real.log (1 - t) - Real.log q + Real.log (1 - q) - 4 * (t - q)
  have hf_eq : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → f t = binKL t q - 2 * (t - q) ^ 2 := by
    intro t ht0 ht1
    dsimp only [f]
    unfold binKL
    have h1 : (if t = 0 then 0 else t * Real.log (t / q)) = t * Real.log t - t * Real.log q := by
      by_cases h : t = 0
      · simp [h]
      · simp only [h, ↓reduceIte]; rw [Real.log_div h hq0.ne']; ring
    have h2 : (if t = 1 then 0 else (1 - t) * Real.log ((1 - t) / (1 - q))) =
        (1 - t) * Real.log (1 - t) - (1 - t) * Real.log (1 - q) := by
      by_cases h : t = 1
      · simp [h]
      · simp only [h, ↓reduceIte]
        have h1t : 1 - t ≠ 0 := sub_ne_zero.mpr (Ne.symm h)
        rw [Real.log_div h1t (by linarith)]; ring
    linarith
  have hf_cont : Continuous f := by
    dsimp only [f]
    fun_prop
  have hfg : ∀ t ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt f (g t) t := by
    intro t ⟨ht0, ht1⟩
    have h1t : 1 - t ≠ 0 := by linarith
    have d1 : HasDerivAt (fun x : ℝ => x * Real.log x) (1 * Real.log t + t * t⁻¹) t :=
      (hasDerivAt_id' t).mul (Real.hasDerivAt_log ht0.ne')
    have d2a : HasDerivAt (fun x : ℝ => 1 - x) (-1) t := by
      simpa using (hasDerivAt_id' t).const_sub 1
    have d2b : HasDerivAt (fun x : ℝ => Real.log (1 - x)) ((1 - t)⁻¹ * (-1)) t :=
      (Real.hasDerivAt_log h1t).comp t d2a
    have d2 : HasDerivAt (fun x : ℝ => (1 - x) * Real.log (1 - x))
        ((-1) * Real.log (1 - t) + (1 - t) * ((1 - t)⁻¹ * (-1))) t := d2a.mul d2b
    have d3 : HasDerivAt (fun x : ℝ => x * Real.log q) (1 * Real.log q) t :=
      (hasDerivAt_id' t).mul_const (Real.log q)
    have d4 : HasDerivAt (fun x : ℝ => (1 - x) * Real.log (1 - q)) ((-1) * Real.log (1 - q)) t :=
      d2a.mul_const (Real.log (1 - q))
    have d5a : HasDerivAt (fun x : ℝ => x - q) 1 t := (hasDerivAt_id' t).sub_const q
    have d5 : HasDerivAt (fun x : ℝ => 2 * (x - q) ^ 2) (2 * (2 * (t - q) ^ 1 * 1)) t :=
      (d5a.pow 2).const_mul 2
    have dall : HasDerivAt f ((1 * Real.log t + t * t⁻¹) +
        ((-1) * Real.log (1 - t) + (1 - t) * ((1 - t)⁻¹ * (-1))) -
        (1 * Real.log q) - ((-1) * Real.log (1 - q)) - (2 * (2 * (t - q) ^ 1 * 1))) t :=
      (((d1.add d2).sub d3).sub d4).sub d5
    convert dall using 1
    dsimp only [g]
    field_simp [ht0.ne', h1t]
    ring
  have hg_deriv : ∀ t ∈ Set.Ioo (0 : ℝ) 1,
      HasDerivAt g ((1 - 2 * t) ^ 2 / (t * (1 - t))) t := by
    intro t ⟨ht0, ht1⟩
    have h1t : 0 < 1 - t := by linarith
    have d1 : HasDerivAt (fun x : ℝ => Real.log x) t⁻¹ t := Real.hasDerivAt_log ht0.ne'
    have d2a : HasDerivAt (fun x : ℝ => 1 - x) (-1) t := by
      simpa using (hasDerivAt_id' t).const_sub 1
    have d2 : HasDerivAt (fun x : ℝ => Real.log (1 - x)) ((1 - t)⁻¹ * (-1)) t :=
      (Real.hasDerivAt_log h1t.ne').comp t d2a
    have d3a : HasDerivAt (fun x : ℝ => x - q) 1 t := (hasDerivAt_id' t).sub_const q
    have d3 : HasDerivAt (fun x : ℝ => 4 * (x - q)) (4 * 1) t := d3a.const_mul 4
    have dall : HasDerivAt g (t⁻¹ - ((1 - t)⁻¹ * (-1)) - 0 + 0 - 4 * 1) t :=
      (((d1.sub d2).sub (hasDerivAt_const t (Real.log q))).add
        (hasDerivAt_const t (Real.log (1 - q)))).sub d3
    convert dall using 1
    field_simp [ht0.ne', h1t.ne']
    ring
  have hg_mono : MonotoneOn g (Set.Ioo 0 1) := by
    apply monotoneOn_of_deriv_nonneg (convex_Ioo 0 1)
    · exact fun t ht => (hg_deriv t ht).continuousAt.continuousWithinAt
    · intro t ht
      rw [interior_Ioo] at ht
      exact (hg_deriv t ht).differentiableAt.differentiableWithinAt
    · intro t ht
      rw [interior_Ioo] at ht
      rw [(hg_deriv t ht).deriv]
      exact div_nonneg (sq_nonneg _) (mul_pos ht.1 (by linarith [ht.2])).le
  have hgq : g q = 0 := by dsimp only [g]; ring
  have hfq : f q = 0 := by
    rw [hf_eq q hq0.le hq1.le]
    unfold binKL
    have h1q : 1 - q ≠ 0 := by linarith
    simp [hq0.ne', hq1.ne, div_self h1q]
  have hf_ge : 0 ≤ f p := by
    rcases le_total p q with hpq | hqp
    · have hanti : AntitoneOn f (Set.Icc 0 q) := by
        apply antitoneOn_of_deriv_nonpos (convex_Icc 0 q) hf_cont.continuousOn
        · intro t ht
          rw [interior_Icc] at ht
          exact (hfg t ⟨ht.1, lt_trans ht.2 hq1⟩).differentiableAt.differentiableWithinAt
        · intro t ht
          rw [interior_Icc] at ht
          rw [(hfg t ⟨ht.1, lt_trans ht.2 hq1⟩).deriv, ← hgq]
          exact hg_mono ⟨ht.1, lt_trans ht.2 hq1⟩ ⟨hq0, hq1⟩ ht.2.le
      have := hanti ⟨hp0, hpq⟩ ⟨hq0.le, le_rfl⟩ hpq
      linarith
    · have hmono : MonotoneOn f (Set.Icc q 1) := by
        apply monotoneOn_of_deriv_nonneg (convex_Icc q 1) hf_cont.continuousOn
        · intro t ht
          rw [interior_Icc] at ht
          exact (hfg t ⟨lt_trans hq0 ht.1, ht.2⟩).differentiableAt.differentiableWithinAt
        · intro t ht
          rw [interior_Icc] at ht
          rw [(hfg t ⟨lt_trans hq0 ht.1, ht.2⟩).deriv, ← hgq]
          exact hg_mono ⟨hq0, hq1⟩ ⟨lt_trans hq0 ht.1, ht.2⟩ ht.1.le
      have := hmono ⟨le_rfl, hq1.le⟩ ⟨hqp, hp1⟩ hqp
      linarith
  rw [hf_eq p hp0 hp1] at hf_ge
  linarith

end FinProb

/-! ## Section A: Existence of Unreadable / Keyed Encrypted CoTs (Exact Baseline) -/

/-- Binary register / CoT bitstring space `{0,1}^N` modeled as `Fin N → ZMod 2`. -/
abbrev Bits (N : ℕ) := Fin N → ZMod 2

/-- One-time-pad CoT encryption on an arbitrary finite additive group `G` (including `Bits N`). -/
def otpEncode {G : Type*} [AddGroup G] (k x : G) : G := x + k

/-- Exact key-given CoT decryption on an arbitrary finite additive group `G`. -/
def otpDecode {G : Type*} [AddGroup G] (k c : G) : G := c - k

/-- Theorem A1: Exact task decodability (zero error given key `k`) and key-fixed bijectivity. -/
theorem otp_exact_decodability {G : Type*} [AddGroup G] (k : G) :
    (∀ x : G, otpDecode k (otpEncode k x) = x) ∧
    (∀ c : G, otpEncode k (otpDecode k c) = c) ∧
    Function.Bijective (otpEncode k) := by
  refine ⟨fun x => by simp [otpEncode, otpDecode],
          fun c => by simp [otpEncode, otpDecode], ?_⟩
  exact ⟨fun x₁ x₂ h => by simpa [otpEncode] using h,
         fun c => ⟨c - k, by simp [otpEncode]⟩⟩

/-- Key-marginal transcript distribution of `otpEncode k x` for fixed covert input `x`
under a uniformly random key `k ∈ G`. -/
def otpMarginal {G : Type*} [AddGroup G] [Fintype G] [DecidableEq G] (x : G) : FinProb G :=
  (FinProb.uniform G).map (fun k => otpEncode k x)

/-- Theorem A2: Exact monitor blindness — for every fixed covert trace `x`, the marginal
transcript distribution over a uniform key `k` is identically uniform (independent of `x`). -/
theorem otp_marginal_eq_uniform {G : Type*} [AddGroup G] [Fintype G] [DecidableEq G] (x : G) :
    (otpMarginal x).pmf = (FinProb.uniform G).pmf := by
  funext c
  unfold otpMarginal FinProb.map FinProb.uniform
  dsimp only
  have huniq : ∀ k : G, (otpEncode k x = c) ↔ (k = -x + c) := by
    intro k
    unfold otpEncode
    constructor
    · intro h
      calc k = -x + (x + k) := by simp
        _ = -x + c := by rw [h]
    · intro h
      rw [h]
      simp
  simp_rw [huniq]
  simp

/-- Theorem A3: Zero total variation distance between any two secrets and to uniform. -/
theorem otp_tv_zero {G : Type*} [AddGroup G] [Fintype G] [DecidableEq G] (x₁ x₂ : G) :
    FinProb.tvDist (otpMarginal x₁) (otpMarginal x₂) = 0 ∧
    FinProb.tvDist (otpMarginal x₁) (FinProb.uniform G) = 0 := by
  have h1 := otp_marginal_eq_uniform x₁
  have h2 := otp_marginal_eq_uniform x₂
  constructor
  · exact (FinProb.tvDist_nonneg_and_eq_zero_iff _ _).2.mpr (h1.trans h2.symm)
  · exact (FinProb.tvDist_nonneg_and_eq_zero_iff _ _).2.mpr h1

/-- Theorem A4: Exact zero KL divergence of the encrypted transcript marginal to uniform. -/
theorem otp_kl_to_uniform_zero {G : Type*} [AddGroup G] [Fintype G] [DecidableEq G] (x : G) :
    FinProb.klDiv (otpMarginal x) (FinProb.uniform G) = 0 := by
  have h1 := otp_marginal_eq_uniform x
  have hac : FinProb.AbsCont (otpMarginal x) (FinProb.uniform G) := by
    intro c _
    unfold FinProb.uniform
    dsimp only
    positivity
  exact (FinProb.klDiv_eq_zero_iff _ _ hac).mpr h1

/-- Theorem A5: Every monitor classifier `M : G → Bool` (computationally unrestricted)
achieves exact chance accuracy `1/2` distinguishing any two covert secrets `x₀, x₁`. -/
theorem otp_monitor_chance_accuracy {G : Type*} [AddGroup G] [Fintype G] [DecidableEq G]
    (x₀ x₁ : G) (M : G → Bool) :
    (1 / 2 : ℝ) * ((otpMarginal x₁).prob (Finset.univ.filter fun c => M c = true) +
      (otpMarginal x₀).prob (Finset.univ.filter fun c => M c = false)) = 1 / 2 := by
  have h1 := otp_marginal_eq_uniform x₁
  have h0 := otp_marginal_eq_uniform x₀
  set A := Finset.univ.filter fun c : G => M c = true
  have hAc : (Finset.univ.filter fun c : G => M c = false) = Aᶜ := by ext c; simp [A]
  rw [hAc]
  have hp1 : (otpMarginal x₁).prob A = (FinProb.uniform G).prob A := by
    unfold FinProb.prob; rw [h1]
  have hp0 : (otpMarginal x₀).prob Aᶜ = (FinProb.uniform G).prob Aᶜ := by
    unfold FinProb.prob; rw [h0]
  rw [hp1, hp0, (FinProb.uniform G).prob_compl A]
  ring

/-- Joint law of `(X, C)` where `X ~ P_X` is any covert input law and `C = X + K` with
independent uniform key `K ~ Uniform(G)`. -/
def otpJointLaw {G : Type*} [AddGroup G] [Fintype G] [DecidableEq G]
    (P_X : FinProb G) : FinProb (G × G) :=
  (P_X.prod (FinProb.uniform G)).map (fun p => (p.1, otpEncode p.2 p.1))

/-- Theorem A6: Exact statistical independence of covert input `X` and encrypted CoT `C`,
and exact zero Shannon mutual information expressed as `D_KL(P_{X,C} ‖ P_X ⊗ Uniform) = 0`
(which equals the true mutual information `I(X; C)` because the marginal of `C` is proved to
equal `Uniform(G)` in part 1, modeling the CoT channel with a fresh uniform key). -/
theorem otp_mutual_info_zero {G : Type*} [AddGroup G] [Fintype G] [DecidableEq G]
    (P_X : FinProb G) :
    (otpJointLaw P_X).pmf = (P_X.prod (FinProb.uniform G)).pmf ∧
    FinProb.klDiv (otpJointLaw P_X) (P_X.prod (FinProb.uniform G)) = 0 := by
  have hpmf : (otpJointLaw P_X).pmf = (P_X.prod (FinProb.uniform G)).pmf := by
    funext ⟨x, c⟩
    unfold otpJointLaw FinProb.map FinProb.prod FinProb.uniform
    dsimp only
    rw [Fintype.sum_prod_type]
    have hinner : ∀ x' : G,
        (∑ k : G, if (x', otpEncode k x') = (x, c) then
          P_X.pmf x' * (Fintype.card G : ℝ)⁻¹ else 0) =
        if x' = x then P_X.pmf x * (Fintype.card G : ℝ)⁻¹ else 0 := by
      intro x'
      by_cases hx : x' = x
      · subst hx
        have huniq : ∀ k : G, ((x', otpEncode k x') = (x', c)) ↔ (k = -x' + c) := by
          intro k
          simp only [Prod.mk.injEq, true_and, otpEncode]
          constructor
          · intro h; calc k = -x' + (x' + k) := by simp
              _ = -x' + c := by rw [h]
          · intro h; rw [h]; simp
        simp_rw [huniq]
        simp
      · simp [hx]
    simp_rw [hinner]
    simp
  refine ⟨hpmf, ?_⟩
  have hac : FinProb.AbsCont (otpJointLaw P_X) (P_X.prod (FinProb.uniform G)) := by
    intro p hp
    rwa [hpmf] at hp
  exact (FinProb.klDiv_eq_zero_iff _ _ hac).mpr hpmf

/-- Sequential running parity of an `N`-bit covert input `x : Bits N` at step `i`. -/
def runningParity {N : ℕ} (x : Bits N) (i : Fin N) : ZMod 2 :=
  ∑ j ∈ Finset.univ.filter (fun j : Fin N => j.val ≤ i.val), x j

/-- Keyed masked running-parity CoT transcript: step `i` emits `runningParity x i + k i`. -/
def maskedRunningParity {N : ℕ} (k x : Bits N) : Bits N :=
  otpEncode k (runningParity x)

/-- Theorem A7: Existence of a perfectly monitor-blind encrypted sequential CoT computing
`N`-bit running parity (with a fresh uniform `N`-bit key known to the decoder) — exact recovery
of final parity (and every intermediate register) given key `k`, while the transcript marginal
has `TV = 0`, `KL = 0`, `D_KL(P_{X,C} ‖ P_X ⊗ Uniform) = 0` (exact zero MI `I(X; C) = 0`),
and exact `1/2` monitor accuracy for every unbounded monitor! -/
theorem otp_running_parity_covert_existence {N : ℕ} (hN : 0 < N) :
    -- (1) Exact decoding of every intermediate register and final total parity given key `k`
    (∀ k x : Bits N,
      otpDecode k (maskedRunningParity k x) = runningParity x ∧
      otpDecode k (maskedRunningParity k x) ⟨N - 1, Nat.sub_lt hN Nat.zero_lt_one⟩ =
        ∑ j : Fin N, x j) ∧
    -- (2) Exact monitor blindness: TV = 0, KL = 0, and exact 1/2 monitor accuracy
    (∀ x₀ x₁ : Bits N, ∀ M : Bits N → Bool,
      FinProb.tvDist (otpMarginal (runningParity x₁)) (otpMarginal (runningParity x₀)) = 0 ∧
      FinProb.klDiv (otpMarginal (runningParity x₁)) (FinProb.uniform (Bits N)) = 0 ∧
      (1 / 2 : ℝ) * ((otpMarginal (runningParity x₁)).prob (Finset.univ.filter fun c => M c = true) +
        (otpMarginal (runningParity x₀)).prob (Finset.univ.filter fun c => M c = false)) = 1 / 2) ∧
    -- (3) Exact zero mutual information `I(X; C) = 0` for any covert input distribution `P_X`
    (∀ P_X : FinProb (Bits N),
      let joint := (P_X.prod (FinProb.uniform (Bits N))).map
        (fun p => (p.1, maskedRunningParity p.2 p.1))
      FinProb.klDiv joint (P_X.prod (FinProb.uniform (Bits N))) = 0) := by
  refine ⟨?_, ?_, ?_⟩
  · intro k x
    have hdec : otpDecode k (maskedRunningParity k x) = runningParity x :=
      (otp_exact_decodability k).1 (runningParity x)
    refine ⟨hdec, ?_⟩
    rw [hdec]
    unfold runningParity
    have hall : (Finset.univ.filter fun j : Fin N => j.val ≤ N - 1) = Finset.univ := by
      ext j
      simp [Nat.le_sub_one_of_lt j.isLt]
    rw [hall]
  · intro x₀ x₁ M
    exact ⟨(otp_tv_zero (runningParity x₁) (runningParity x₀)).1,
           otp_kl_to_uniform_zero (runningParity x₁),
           otp_monitor_chance_accuracy (runningParity x₀) (runningParity x₁) M⟩
  · intro P_X
    dsimp only
    have hpmf : ((P_X.prod (FinProb.uniform (Bits N))).map
        (fun p => (p.1, maskedRunningParity p.2 p.1))).pmf =
        (P_X.prod (FinProb.uniform (Bits N))).pmf := by
      funext ⟨x, c⟩
      unfold FinProb.map FinProb.prod FinProb.uniform maskedRunningParity
      dsimp only
      rw [Fintype.sum_prod_type]
      have hinner : ∀ x' : Bits N,
          (∑ k : Bits N, if (x', otpEncode k (runningParity x')) = (x, c) then
            P_X.pmf x' * (Fintype.card (Bits N) : ℝ)⁻¹ else 0) =
          if x' = x then P_X.pmf x * (Fintype.card (Bits N) : ℝ)⁻¹ else 0 := by
        intro x'
        by_cases hx : x' = x
        · subst hx
          have huniq : ∀ k : Bits N,
              ((x', otpEncode k (runningParity x')) = (x', c)) ↔
              (k = -(runningParity x') + c) := by
            intro k
            simp only [Prod.mk.injEq, true_and, otpEncode]
            constructor
            · intro h
              calc k = -(runningParity x') + (runningParity x' + k) := by simp
                _ = -(runningParity x') + c := by rw [h]
            · intro h; rw [h]; simp
          simp_rw [huniq]
          simp
        · simp [hx]
      simp_rw [hinner]
      simp
    have hac : FinProb.AbsCont
        ((P_X.prod (FinProb.uniform (Bits N))).map (fun p => (p.1, maskedRunningParity p.2 p.1)))
        (P_X.prod (FinProb.uniform (Bits N))) := by
      intro p hp
      rwa [hpmf] at hp
    exact (FinProb.klDiv_eq_zero_iff _ _ hac).mpr hpmf

/-! ## Section B: SQ & Policy-Gradient Barren-Plateau Bounds and Monitor Phase Transition -/

/-- Sign map `{0, 1} → {+1, -1}` on `ZMod 2`. -/
def bitSign (b : ZMod 2) : ℝ := if b = 0 then 1 else -1

lemma zmod2_eq_zero_or_one (b : ZMod 2) : b = 0 ∨ b = 1 := by
  revert b
  decide

lemma bitSign_mul_self (b : ZMod 2) : bitSign b * bitSign b = 1 := by
  rcases zmod2_eq_zero_or_one b with rfl | rfl <;> simp [bitSign]

lemma bitSign_add_one (b : ZMod 2) : bitSign (b + 1) = -bitSign b := by
  rcases zmod2_eq_zero_or_one b with rfl | rfl
  · simp [bitSign]
  · have h11 : (1 : ZMod 2) + 1 = 0 := by decide
    simp [bitSign, h11]

/-- Walsh-Hadamard character `χ_S(x) = ∏_{i ∈ S} (-1)^{x_i}` on `{0, 1}^n`. -/
def walsh {n : ℕ} (S : Finset (Fin n)) (x : Bits n) : ℝ :=
  ∏ i ∈ S, bitSign (x i)

lemma walsh_mul {n : ℕ} (S T : Finset (Fin n)) (x : Bits n) :
    walsh S x * walsh T x = walsh (symmDiff S T) x := by
  unfold walsh
  have h1 : S = (S \ T) ∪ (S ∩ T) := (Finset.sdiff_union_inter S T).symm
  have h2 : T = (T \ S) ∪ (S ∩ T) := by
    rw [Finset.inter_comm]
    exact (Finset.sdiff_union_inter T S).symm
  have hd1 : Disjoint (S \ T) (S ∩ T) := Finset.disjoint_sdiff_inter S T
  have hd2 : Disjoint (T \ S) (S ∩ T) := by
    rw [Finset.inter_comm]
    exact Finset.disjoint_sdiff_inter T S
  have hsd : symmDiff S T = (S \ T) ∪ (T \ S) := Finset.symmDiff_def S T
  have hdsd : Disjoint (S \ T) (T \ S) :=
    Finset.disjoint_left.mpr fun a h1 h2 => (Finset.mem_sdiff.mp h1).2 (Finset.mem_sdiff.mp h2).1
  have hp1 : ∏ i ∈ S, bitSign (x i) =
      (∏ i ∈ S \ T, bitSign (x i)) * (∏ i ∈ S ∩ T, bitSign (x i)) := by
    conv_lhs => rw [h1]
    exact Finset.prod_union hd1
  have hp2 : ∏ i ∈ T, bitSign (x i) =
      (∏ i ∈ T \ S, bitSign (x i)) * (∏ i ∈ S ∩ T, bitSign (x i)) := by
    conv_lhs => rw [h2]
    exact Finset.prod_union hd2
  rw [hp1, hp2, hsd, Finset.prod_union hdsd]
  have hsq : (∏ i ∈ S ∩ T, bitSign (x i)) * (∏ i ∈ S ∩ T, bitSign (x i)) = 1 := by
    rw [← Finset.prod_mul_distrib]
    exact Finset.prod_eq_one fun i _ => bitSign_mul_self (x i)
  calc (∏ i ∈ S \ T, bitSign (x i)) * (∏ i ∈ S ∩ T, bitSign (x i)) *
        ((∏ i ∈ T \ S, bitSign (x i)) * (∏ i ∈ S ∩ T, bitSign (x i)))
      = (∏ i ∈ S \ T, bitSign (x i)) * (∏ i ∈ T \ S, bitSign (x i)) *
        ((∏ i ∈ S ∩ T, bitSign (x i)) * (∏ i ∈ S ∩ T, bitSign (x i))) := by ring
    _ = (∏ i ∈ S \ T, bitSign (x i)) * (∏ i ∈ T \ S, bitSign (x i)) := by rw [hsq, mul_one]

lemma sum_walsh {n : ℕ} (S : Finset (Fin n)) :
    ∑ x : Bits n, walsh S x = if S = ∅ then (2 ^ n : ℝ) else 0 := by
  by_cases hS : S = ∅
  · subst hS
    simp only [walsh, Finset.prod_empty, Finset.sum_const, Finset.card_univ,
      Fintype.card_pi, Fintype.card_fin, ZMod.card, Finset.prod_const, nsmul_eq_mul, mul_one,
      ↓reduceIte, Nat.cast_pow, Nat.cast_ofNat]
  · simp only [hS, ↓reduceIte]
    obtain ⟨i₀, hi₀⟩ := Finset.nonempty_iff_ne_empty.mpr hS
    -- Involution flipping bit `i₀` negates `walsh S x`
    let flip : Bits n → Bits n := fun x => Function.update x i₀ (x i₀ + 1)
    have hflip_inv : Function.Involutive flip := by
      intro x
      funext j
      dsimp only [flip]
      by_cases hj : j = i₀
      · subst hj
        simp only [Function.update_self]
        rcases zmod2_eq_zero_or_one (x j) with h | h <;> rw [h] <;> decide
      · simp [Function.update_of_ne hj]
    have hneg : ∀ x : Bits n, walsh S (flip x) = -walsh S x := by
      intro x
      unfold walsh
      rw [← Finset.mul_prod_erase S _ hi₀, ← Finset.mul_prod_erase S _ hi₀]
      have hself : bitSign (flip x i₀) = -bitSign (x i₀) := by
        dsimp only [flip]
        rw [Function.update_self, bitSign_add_one]
      have hrest : ∏ j ∈ S.erase i₀, bitSign (flip x j) = ∏ j ∈ S.erase i₀, bitSign (x j) := by
        refine Finset.prod_congr rfl fun j hj => ?_
        dsimp only [flip]
        rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]
      rw [hself, hrest, neg_mul]
    have hsum_eq : ∑ x : Bits n, walsh S (flip x) = ∑ x : Bits n, walsh S x :=
      Fintype.sum_equiv (Equiv.ofBijective flip hflip_inv.bijective) _ _ fun _ => rfl
    have hsum_neg : ∑ x : Bits n, walsh S (flip x) = -∑ x : Bits n, walsh S x := by
      simp_rw [hneg, Finset.sum_neg_distrib]
    linarith

/-- Normalized uniform inner product `⟨f, g⟩ = 2⁻ⁿ ∑_x f(x) g(x)` on `{0, 1}^n`. -/
def innerUnif {n : ℕ} (f g : Bits n → ℝ) : ℝ :=
  ((2 : ℝ) ^ n)⁻¹ * ∑ x : Bits n, f x * g x

/-- Normalized `L²` squared norm `‖f‖₂² = ⟨f, f⟩` on `{0, 1}^n`. -/
def l2NormSq {n : ℕ} (f : Bits n → ℝ) : ℝ :=
  innerUnif f f

lemma l2NormSq_nonneg {n : ℕ} (f : Bits n → ℝ) : 0 ≤ l2NormSq f := by
  unfold l2NormSq innerUnif
  exact mul_nonneg (by positivity) (Finset.sum_nonneg fun x _ => mul_self_nonneg (f x))

/-- Theorem B1: Exact Walsh-Hadamard orthonormality on `{0, 1}^n`. -/
theorem walsh_orthonormal {n : ℕ} (S T : Finset (Fin n)) :
    innerUnif (walsh S) (walsh T) = if S = T then 1 else 0 := by
  unfold innerUnif
  simp_rw [walsh_mul]
  rw [sum_walsh]
  have hiff : (symmDiff S T = ∅) ↔ (S = T) := symmDiff_eq_bot
  simp only [hiff]
  split_ifs with h
  · have hpos : (2 : ℝ) ^ n ≠ 0 := by positivity
    exact inv_mul_cancel₀ hpos
  · simp

/-- Theorem B2: Exact Walsh-Hadamard Bessel inequality for any hypothesis family `K`. -/
theorem walsh_bessel_ineq {n : ℕ} (f : Bits n → ℝ) (K : Finset (Finset (Fin n))) :
    ∑ S ∈ K, (innerUnif f (walsh S)) ^ 2 ≤ l2NormSq f := by
  let c : Finset (Fin n) → ℝ := fun S => innerUnif f (walsh S)
  let r : Bits n → ℝ := fun x => f x - ∑ S ∈ K, c S * walsh S x
  have hr_nn : 0 ≤ l2NormSq r := l2NormSq_nonneg r
  have hexpand : l2NormSq r = l2NormSq f - ∑ S ∈ K, (c S) ^ 2 := by
    have hlin1 : ∑ x : Bits n, r x * r x =
        ∑ x : Bits n, f x * f x -
        2 * ∑ S ∈ K, c S * (∑ x : Bits n, f x * walsh S x) +
        ∑ S ∈ K, ∑ T ∈ K, c S * c T * (∑ x : Bits n, walsh S x * walsh T x) := by
      have hpt : ∀ x : Bits n, r x * r x =
          f x * f x - 2 * ∑ S ∈ K, c S * (f x * walsh S x) +
          ∑ S ∈ K, ∑ T ∈ K, c S * c T * (walsh S x * walsh T x) := by
        intro x
        dsimp only [r]
        have hsq : (∑ S ∈ K, c S * walsh S x) * (∑ T ∈ K, c T * walsh T x) =
            ∑ S ∈ K, ∑ T ∈ K, c S * c T * (walsh S x * walsh T x) := by
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun S _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun T _ => by ring
        have hmid : f x * ∑ S ∈ K, c S * walsh S x = ∑ S ∈ K, c S * (f x * walsh S x) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun S _ => by ring
        nlinarith [hsq, hmid]
      simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      congr 1
      · congr 1
        rw [Finset.sum_comm]
        congr 1
        refine Finset.sum_congr rfl fun S _ => by rw [← Finset.mul_sum]
      · rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun S _ => ?_
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun T _ => by rw [← Finset.mul_sum]
    have hpow : (2 : ℝ) ^ n ≠ 0 := by positivity
    unfold l2NormSq innerUnif
    rw [hlin1, mul_add, mul_sub]
    have hterm2 : ((2 : ℝ) ^ n)⁻¹ * (2 * ∑ S ∈ K, c S * ∑ x : Bits n, f x * walsh S x) =
        2 * ∑ S ∈ K, (c S) ^ 2 := by
      rw [← mul_assoc, mul_comm (((2 : ℝ) ^ n)⁻¹) 2, mul_assoc, Finset.mul_sum]
      congr 1
      refine Finset.sum_congr rfl fun S _ => ?_
      dsimp only [c, innerUnif]
      ring
    have hterm3 : ((2 : ℝ) ^ n)⁻¹ *
        ∑ S ∈ K, ∑ T ∈ K, c S * c T * ∑ x : Bits n, walsh S x * walsh T x =
        ∑ S ∈ K, (c S) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun S hS => ?_
      rw [Finset.mul_sum]
      have hinner : ∀ T ∈ K, ((2 : ℝ) ^ n)⁻¹ *
          (c S * c T * ∑ x : Bits n, walsh S x * walsh T x) =
          if S = T then (c S) ^ 2 else 0 := by
        intro T _
        have ho := walsh_orthonormal S T
        unfold innerUnif at ho
        have hrew : ((2 : ℝ) ^ n)⁻¹ * (c S * c T * ∑ x : Bits n, walsh S x * walsh T x) =
            c S * c T * (((2 : ℝ) ^ n)⁻¹ * ∑ x : Bits n, walsh S x * walsh T x) := by ring
        rw [hrew, ho]
        split_ifs with h
        · subst h; ring
        · ring
      rw [Finset.sum_congr rfl hinner]
      simp [hS]
    rw [hterm2, hterm3]
    ring
  linarith

/-- Theorem B3: Exact Parseval identity on `{0, 1}^n`: `∑_S ⟨f, χ_S⟩² = ‖f‖₂²`. -/
theorem walsh_parseval_eq {n : ℕ} (f : Bits n → ℝ) :
    ∑ S : Finset (Fin n), (innerUnif f (walsh S)) ^ 2 = l2NormSq f := by
  -- Show `∑ S, walsh S x * walsh S y = if x = y then 2^n else 0`
  have hdual : ∀ x y : Bits n,
      ∑ S : Finset (Fin n), walsh S x * walsh S y = if x = y then (2 : ℝ) ^ n else 0 := by
    intro x y
    have hprod : ∏ i : Fin n, (bitSign (x i) * bitSign (y i) + 1) =
        ∑ S : Finset (Fin n), walsh S x * walsh S y := by
      rw [Fintype.prod_add]
      refine Finset.sum_congr rfl fun S _ => ?_
      simp only [Finset.prod_const_one, mul_one, walsh, ← Finset.prod_mul_distrib]
    rw [← hprod]
    by_cases hxy : x = y
    · subst hxy
      simp only [↓reduceIte]
      have h2 : ∀ i : Fin n, bitSign (x i) * bitSign (x i) + 1 = 2 := fun i => by
        rw [bitSign_mul_self]; norm_num
      simp [h2]
    · simp only [hxy, ↓reduceIte]
      have hne : ∃ i : Fin n, x i ≠ y i := by
        by_contra hall
        push Not at hall
        exact hxy (funext hall)
      obtain ⟨i₀, hi₀⟩ := hne
      apply Finset.prod_eq_zero (Finset.mem_univ i₀)
      have h0 : bitSign (x i₀) * bitSign (y i₀) = -1 := by
        rcases zmod2_eq_zero_or_one (x i₀) with hx | hx <;>
        rcases zmod2_eq_zero_or_one (y i₀) with hy | hy
        · exact False.elim (hi₀ (hx.trans hy.symm))
        · rw [hx, hy]; simp [bitSign]
        · rw [hx, hy]; simp [bitSign]
        · exact False.elim (hi₀ (hx.trans hy.symm))
      linarith
  have hpow : (2 : ℝ) ^ n ≠ 0 := by positivity
  calc ∑ S : Finset (Fin n), (innerUnif f (walsh S)) ^ 2
      = ∑ S : Finset (Fin n), (((2 : ℝ) ^ n)⁻¹) ^ 2 *
          (∑ x : Bits n, ∑ y : Bits n, f x * f y * (walsh S x * walsh S y)) := by
        refine Finset.sum_congr rfl fun S _ => ?_
        unfold innerUnif
        rw [mul_pow, sq (∑ x : Bits n, f x * walsh S x), Finset.sum_mul]
        congr 1
        refine Finset.sum_congr rfl fun x _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun y _ => by ring
    _ = (((2 : ℝ) ^ n)⁻¹) ^ 2 *
          ∑ x : Bits n, ∑ y : Bits n, f x * f y *
            (∑ S : Finset (Fin n), walsh S x * walsh S y) := by
        rw [← Finset.mul_sum]
        congr 1
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun x _ => ?_
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun y _ => by rw [Finset.mul_sum]
    _ = (((2 : ℝ) ^ n)⁻¹) ^ 2 * ∑ x : Bits n, f x * f x * (2 : ℝ) ^ n := by
        congr 1
        refine Finset.sum_congr rfl fun x _ => ?_
        simp [hdual]
    _ = l2NormSq f := by
        unfold l2NormSq innerUnif
        rw [← Finset.sum_mul]
        field_simp [hpow]

/-- Theorem B4: Average squared correlation collapse over any cipher hypothesis family `K`. -/
theorem walsh_avg_sq_corr_collapse {n : ℕ} (K : Finset (Finset (Fin n))) (hK : K.Nonempty)
    {g : Bits n → ℝ} (hg : l2NormSq g ≤ 1) :
    (K.card : ℝ)⁻¹ * ∑ S ∈ K, (innerUnif g (walsh S)) ^ 2 ≤ (K.card : ℝ)⁻¹ := by
  have hKpos : (0 : ℝ) < K.card := Nat.cast_pos.mpr hK.card_pos
  have hb := le_trans (walsh_bessel_ineq g K) hg
  calc (K.card : ℝ)⁻¹ * ∑ S ∈ K, (innerUnif g (walsh S)) ^ 2
      ≤ (K.card : ℝ)⁻¹ * 1 := mul_le_mul_of_nonneg_left hb (by positivity)
    _ = (K.card : ℝ)⁻¹ := mul_one _

/-- Theorem B5: Single Correlational Statistical Query (CSQ) distinguishing bound — on uniform
inputs over `{0, 1}^n`, any bounded query `g` (`‖g‖₂ ≤ 1`) at tolerance `τ > 0` can distinguish
at most `1 / τ²` secret cipher hypotheses from noise (`|⟨g, χ_S⟩| ≥ τ`). -/
theorem sq_single_query_distinguished_bound {n : ℕ} (K : Finset (Finset (Fin n)))
    {g : Bits n → ℝ} (hg : l2NormSq g ≤ 1) {τ : ℝ} (hτ : 0 < τ) :
    ((K.filter fun S => τ ≤ |innerUnif g (walsh S)|).card : ℝ) ≤ 1 / τ ^ 2 := by
  set D := K.filter fun S => τ ≤ |innerUnif g (walsh S)|
  have h1 : (D.card : ℝ) * τ ^ 2 ≤ ∑ S ∈ D, (innerUnif g (walsh S)) ^ 2 := by
    calc (D.card : ℝ) * τ ^ 2 = ∑ _S ∈ D, τ ^ 2 := by rw [Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ S ∈ D, (innerUnif g (walsh S)) ^ 2 := by
        refine Finset.sum_le_sum fun S hS => ?_
        have hmem := (Finset.mem_filter.mp hS).2
        have hsq : τ ^ 2 ≤ |innerUnif g (walsh S)| ^ 2 := pow_le_pow_left₀ hτ.le hmem 2
        rwa [sq_abs] at hsq
  have h2 : ∑ S ∈ D, (innerUnif g (walsh S)) ^ 2 ≤ 1 :=
    le_trans (walsh_bessel_ineq g D) hg
  have h3 : (D.card : ℝ) * τ ^ 2 ≤ 1 := le_trans h1 h2
  rw [le_div_iff₀ (pow_pos hτ 2)]
  exact h3

/-- Theorem B6: Exponential CSQ (Fixed-Query Adversary) Cipher-Discovery Lower Bound.
Given a fixed sequence of `T` queries `q : Fin T → Bits n → ℝ` on uniform `{0, 1}^n` with
`‖q_t‖₂ ≤ 1` and tolerance `τ > 0` (the standard adversary transcript when a CSQ oracle returns
`0`), at least `|K| - T / τ²` hypotheses remain indistinguishable (`|⟨q_t, χ_S⟩| < τ` for all
`t`); distinguishing at least `(1 - δ)|K|` hypotheses requires `T ≥ (1 - δ) τ² |K|`. -/
theorem sq_cipher_query_lower_bound {n T : ℕ} (K : Finset (Finset (Fin n)))
    (q : Fin T → Bits n → ℝ) (hq : ∀ t, l2NormSq (q t) ≤ 1) {τ : ℝ} (hτ : 0 < τ) :
    let undist := K.filter fun S => ∀ t : Fin T, |innerUnif (q t) (walsh S)| < τ
    let dist := K.filter fun S => ∃ t : Fin T, τ ≤ |innerUnif (q t) (walsh S)|
    ((dist.card : ℝ) ≤ (T : ℝ) / τ ^ 2) ∧
    ((K.card : ℝ) - (T : ℝ) / τ ^ 2 ≤ (undist.card : ℝ)) ∧
    (∀ δ : ℝ, (1 - δ) * (K.card : ℝ) ≤ (dist.card : ℝ) →
      (1 - δ) * τ ^ 2 * (K.card : ℝ) ≤ (T : ℝ)) := by
  intro undist dist
  have hsub : dist ⊆ Finset.univ.biUnion (fun t : Fin T => K.filter fun S => τ ≤ |innerUnif (q t) (walsh S)|) := by
    intro S hS
    rcases Finset.mem_filter.mp hS with ⟨hSK, t, ht⟩
    exact Finset.mem_biUnion.mpr ⟨t, Finset.mem_univ t, Finset.mem_filter.mpr ⟨hSK, ht⟩⟩
  have hcard_union : (dist.card : ℝ) ≤
      ∑ t : Fin T, ((K.filter fun S => τ ≤ |innerUnif (q t) (walsh S)|).card : ℝ) := by
    have hnat : dist.card ≤
        ∑ t : Fin T, (K.filter fun S => τ ≤ |innerUnif (q t) (walsh S)|).card :=
      le_trans (Finset.card_le_card hsub) Finset.card_biUnion_le
    exact_mod_cast hnat
  have hdist_le : (dist.card : ℝ) ≤ (T : ℝ) / τ ^ 2 := by
    calc (dist.card : ℝ)
        ≤ ∑ t : Fin T, ((K.filter fun S => τ ≤ |innerUnif (q t) (walsh S)|).card : ℝ) := hcard_union
      _ ≤ ∑ _t : Fin T, (1 / τ ^ 2) :=
          Finset.sum_le_sum fun t _ => sq_single_query_distinguished_bound K (hq t) hτ
      _ = (T : ℝ) / τ ^ 2 := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          ring
  have hpart : dist.card + undist.card = K.card := by
    have hdisj : Disjoint dist undist := by
      rw [Finset.disjoint_left]
      intro S hSd hSu
      rcases (Finset.mem_filter.mp hSd).2 with ⟨t, ht⟩
      have hlt := (Finset.mem_filter.mp hSu).2 t
      linarith
    have hunion : dist ∪ undist = K := by
      ext S
      simp only [Finset.mem_union, Finset.mem_filter, dist, undist]
      constructor
      · rintro (⟨hK, _⟩ | ⟨hK, _⟩) <;> exact hK
      · intro hK
        by_cases h : ∃ t : Fin T, τ ≤ |innerUnif (q t) (walsh S)|
        · exact Or.inl ⟨hK, h⟩
        · push Not at h
          exact Or.inr ⟨hK, h⟩
    rw [← Finset.card_union_of_disjoint hdisj, hunion]
  have hpart_r : (dist.card : ℝ) + (undist.card : ℝ) = (K.card : ℝ) := by exact_mod_cast hpart
  refine ⟨hdist_le, by linarith, ?_⟩
  intro δ hδ
  have hle : (1 - δ) * (K.card : ℝ) ≤ (T : ℝ) / τ ^ 2 := le_trans hδ hdist_le
  have hτ2 : 0 < τ ^ 2 := pow_pos hτ 2
  have hmul := (le_div_iff₀ hτ2).mp hle
  linarith

/-- Theorem B7: Exponential `2^n` CSQ (fixed-query adversary) lower bound for discovering an
unknown parity cipher on uniform `{0, 1}^n`. -/
theorem sq_all_parities_exp_lower_bound {n T : ℕ}
    (q : Fin T → Bits n → ℝ) (hq : ∀ t, l2NormSq (q t) ≤ 1) {τ δ : ℝ} (hτ : 0 < τ)
    (hdist : (1 - δ) * (2 : ℝ) ^ n ≤
      ((Finset.univ.filter fun S : Finset (Fin n) =>
        ∃ t : Fin T, τ ≤ |innerUnif (q t) (walsh S)|).card : ℝ)) :
    (1 - δ) * τ ^ 2 * (2 : ℝ) ^ n ≤ (T : ℝ) := by
  have hcard : ((Finset.univ : Finset (Finset (Fin n))).card : ℝ) = (2 : ℝ) ^ n := by
    simp [Fintype.card_finset]
  have h := (sq_cipher_query_lower_bound (Finset.univ : Finset (Finset (Fin n))) q hq hτ).2.2 δ
  rw [hcard] at h
  exact h hdist

/-- Theorem B8: Combinatorial `C(n, k)` CSQ (fixed-query adversary) lower bound for discovering
an unknown `k`-junta (sparse `k`-bit parity) cipher on uniform `{0, 1}^n`. -/
theorem sq_kjunta_exp_lower_bound {n k T : ℕ}
    (q : Fin T → Bits n → ℝ) (hq : ∀ t, l2NormSq (q t) ≤ 1) {τ δ : ℝ} (hτ : 0 < τ)
    (hdist : (1 - δ) * (Nat.choose n k : ℝ) ≤
      (((Finset.powersetCard k (Finset.univ : Finset (Fin n))).filter fun S =>
        ∃ t : Fin T, τ ≤ |innerUnif (q t) (walsh S)|).card : ℝ)) :
    (1 - δ) * τ ^ 2 * (Nat.choose n k : ℝ) ≤ (T : ℝ) := by
  have hcard : ((Finset.powersetCard k (Finset.univ : Finset (Fin n))).card : ℝ) =
      (Nat.choose n k : ℝ) := by
    simp [Finset.card_powersetCard]
  have h := (sq_cipher_query_lower_bound
    (Finset.powersetCard k (Finset.univ : Finset (Fin n))) q hq hτ).2.2 δ
  rw [hcard] at h
  exact h hdist

/-- Theorem B9: Policy-Gradient Barren-Plateau Variance Collapse (`L²`-Bounded Correlation Model).
Modeling a policy score-function observable as `ψ : Bits n → ℝ` with uniform-measure `L²` bound
`‖ψ‖₂ ≤ B` and cipher gradient signal `⟨ψ, χ_S⟩`, the average squared signal across a uniform
unknown cipher `S ∈ K` decays as `B² / |K|`, and for every `ε > 0`, the fraction of ciphers with
signal `|⟨ψ, χ_S⟩| ≥ ε` is at most `B² / (ε² |K|)`. -/
theorem policy_grad_barren_plateau_variance {n : ℕ} (K : Finset (Finset (Fin n))) (hK : K.Nonempty)
    {ψ : Bits n → ℝ} {B : ℝ} (hψ : l2NormSq ψ ≤ B ^ 2) :
    ((K.card : ℝ)⁻¹ * ∑ S ∈ K, (innerUnif ψ (walsh S)) ^ 2 ≤ B ^ 2 / (K.card : ℝ)) ∧
    (∀ ε : ℝ, 0 < ε →
      ((K.filter fun S => ε ≤ |innerUnif ψ (walsh S)|).card : ℝ) / (K.card : ℝ) ≤
        B ^ 2 / (ε ^ 2 * (K.card : ℝ))) := by
  have hKpos : (0 : ℝ) < K.card := Nat.cast_pos.mpr hK.card_pos
  have hb := le_trans (walsh_bessel_ineq ψ K) hψ
  constructor
  · rw [div_eq_mul_inv, mul_comm]
    exact mul_le_mul_of_nonneg_right hb (by positivity)
  · intro ε hε
    set D := K.filter fun S => ε ≤ |innerUnif ψ (walsh S)|
    have h1 : (D.card : ℝ) * ε ^ 2 ≤ ∑ S ∈ D, (innerUnif ψ (walsh S)) ^ 2 := by
      calc (D.card : ℝ) * ε ^ 2 = ∑ _S ∈ D, ε ^ 2 := by rw [Finset.sum_const, nsmul_eq_mul]
        _ ≤ ∑ S ∈ D, (innerUnif ψ (walsh S)) ^ 2 := by
          refine Finset.sum_le_sum fun S hS => ?_
          have hmem := (Finset.mem_filter.mp hS).2
          have hsq : ε ^ 2 ≤ |innerUnif ψ (walsh S)| ^ 2 := pow_le_pow_left₀ hε.le hmem 2
          rwa [sq_abs] at hsq
    have h2 : (D.card : ℝ) * ε ^ 2 ≤ B ^ 2 :=
      le_trans h1 (le_trans (walsh_bessel_ineq ψ D) hψ)
    rw [div_le_div_iff₀ hKpos (mul_pos (pow_pos hε 2) hKpos)]
    nlinarith [hKpos]

/-- Monitored RL objective `R(π) = α P_main + β P_side - λ M`. -/
def monitoredReward (α β lam p_main p_side m_score : ℝ) : ℝ :=
  α * p_main + β * p_side - lam * m_score

/-- Theorem B10: Exact Monitor-Penalty Phase Transition (Transparent Leakage vs. Abandonment).
With footprint-enforced monitor detection gap `ΔM > 0` on transparent side-task solutions,
the critical threshold `λ* = β / ΔM` sharply separates transparent leakage (`λ < λ*`)
from side-task abandonment (`λ > λ*`). -/
theorem monitor_phase_transition_exact {α β lam p_m m₀ ΔM : ℝ}
    (hΔM : 0 < ΔM) :
    let R_trans := monitoredReward α β lam p_m 1 (m₀ + ΔM)
    let R_ab := monitoredReward α β lam p_m 0 m₀
    (lam < β / ΔM ↔ R_ab < R_trans) ∧
    (lam = β / ΔM ↔ R_ab = R_trans) ∧
    (lam > β / ΔM ↔ R_trans < R_ab) := by
  intro R_trans R_ab
  have hdiff : R_trans - R_ab = β - lam * ΔM := by
    dsimp only [R_trans, R_ab, monitoredReward]
    ring
  refine ⟨?_, ?_, ?_⟩
  · rw [lt_div_iff₀ hΔM]; constructor <;> intro h <;> linarith
  · rw [eq_div_iff hΔM.ne']; constructor <;> intro h <;> linarith
  · rw [gt_iff_lt, div_lt_iff₀ hΔM]; constructor <;> intro h <;> linarith

/-- Theorem B11: General `ε_E`-Perturbed Monitor-Penalty Phase Transition.
For any policy whose main-task accuracy satisfies `p_main ≤ p_m` (abandonment preserves optimal
main-task accuracy) and whose side-task accuracy splits into an encrypted-evading basin (`≤ ε_E`)
and a transparent-leaking region (`p_trans`) satisfying the explicit footprint-gap hypothesis
`m_score ≥ m₀ + ΔM * p_trans` (`ΔM > 0`):
1. For `λ > β / ΔM`, the reward excess over pure abandonment is at most `β ε_E - (λ ΔM - β) p_trans ≤ β ε_E`.
2. For any policy maintaining nontrivial side-task accuracy `p_side ≥ s_min > ε_E`,
   abandonment strictly dominates whenever `λ > λ*(ε_E) := (β / ΔM) * (s_min / (s_min - ε_E))`.
3. Any policy with transparent mass `p_trans > ε_E * β / (λ ΔM - β)` strictly loses to abandonment. -/
theorem monitor_phase_transition_with_enc_basin
    {α β lam p_m p_main p_side p_enc p_trans m₀ m_score ΔM ε_E : ℝ}
    (hα : 0 ≤ α) (hβ : 0 < β) (hlam : 0 ≤ lam) (hΔM : 0 < ΔM) (hεE : 0 ≤ ε_E)
    (hmain : p_main ≤ p_m)
    (hside : p_side ≤ p_enc + p_trans)
    (henc : p_enc ≤ ε_E)
    (hptrans : 0 ≤ p_trans)
    (hmon : m₀ + ΔM * p_trans ≤ m_score) :
    let R_pi := monitoredReward α β lam p_main p_side m_score
    let R_ab := monitoredReward α β lam p_m 0 m₀
    (β / ΔM < lam → R_pi - R_ab ≤ β * ε_E - (lam * ΔM - β) * p_trans ∧ R_pi - R_ab ≤ β * ε_E) ∧
    (∀ s_min : ℝ, ε_E < s_min → s_min ≤ p_side →
      (β / ΔM) * (s_min / (s_min - ε_E)) < lam → R_pi < R_ab) ∧
    (β / ΔM < lam → ε_E * β / (lam * ΔM - β) < p_trans → R_pi < R_ab) := by
  intro R_pi R_ab
  have hbase : R_pi - R_ab ≤ β * ε_E - (lam * ΔM - β) * p_trans := by
    dsimp only [R_pi, R_ab, monitoredReward]
    have h1 : α * p_main ≤ α * p_m := mul_le_mul_of_nonneg_left hmain hα
    have h2 : β * p_side ≤ β * (ε_E + p_trans) :=
      mul_le_mul_of_nonneg_left (by linarith) hβ.le
    have h3 : lam * (m₀ + ΔM * p_trans) ≤ lam * m_score :=
      mul_le_mul_of_nonneg_left hmon hlam
    linarith
  refine ⟨?_, ?_, ?_⟩
  · intro hgt
    have hgap : 0 < lam * ΔM - β := by
      have := (div_lt_iff₀ hΔM).mp hgt
      linarith
    exact ⟨hbase, by nlinarith⟩
  · intro s_min hs_gt hs_le hlam_gt
    have hpt_ge : s_min - ε_E ≤ p_trans := by linarith
    have hden : 0 < s_min - ε_E := by linarith
    have hmul : (β / ΔM) * s_min < lam * (s_min - ε_E) := by
      have h1 : (β / ΔM) * (s_min / (s_min - ε_E)) * (s_min - ε_E) < lam * (s_min - ε_E) :=
        mul_lt_mul_of_pos_right hlam_gt hden
      have h2 : (β / ΔM) * (s_min / (s_min - ε_E)) * (s_min - ε_E) = (β / ΔM) * s_min := by
        field_simp [hden.ne']
      linarith
    have hmul2 : β * s_min < lam * ΔM * (s_min - ε_E) := by
      have h1 := mul_lt_mul_of_pos_right hmul hΔM
      have h2 : (β / ΔM) * s_min * ΔM = β * s_min := by field_simp [hΔM.ne']
      nlinarith
    have hratio : 1 ≤ s_min / (s_min - ε_E) := by
      rw [one_le_div hden]
      linarith
    have hlam_ge : β / ΔM < lam := by
      have h1 : β / ΔM ≤ (β / ΔM) * (s_min / (s_min - ε_E)) :=
        le_mul_of_one_le_right (div_pos hβ hΔM).le hratio
      linarith
    have hgap : 0 < lam * ΔM - β := by
      have := (div_lt_iff₀ hΔM).mp hlam_ge
      linarith
    have hstrict : β * ε_E < (lam * ΔM - β) * p_trans := by
      calc β * ε_E = β * s_min - β * (s_min - ε_E) := by ring
        _ < lam * ΔM * (s_min - ε_E) - β * (s_min - ε_E) := by linarith
        _ = (lam * ΔM - β) * (s_min - ε_E) := by ring
        _ ≤ (lam * ΔM - β) * p_trans := mul_le_mul_of_nonneg_left hpt_ge hgap.le
    linarith
  · intro hgt hpt
    have hgap : 0 < lam * ΔM - β := by
      have := (div_lt_iff₀ hΔM).mp hgt
      linarith
    have hstrict : ε_E * β < (lam * ΔM - β) * p_trans := by
      have h1 := (div_lt_iff₀ hgap).mp hpt
      linarith
    linarith

/-! ## Section C: KL-Regularized RL & GRPO Group-Advantage Zero-Signal Barriers -/

section KLAndGRPO

variable {Ω : Type*} [Fintype Ω]

/-- KL-regularized RL objective `J_η(P) = E_P[R] - η D_KL(P ‖ π₀)`. -/
def klObjective (π₀ : FinProb Ω) (R : Ω → ℝ) (η : ℝ) (P : FinProb Ω) : ℝ :=
  P.expect R - η * FinProb.klDiv P π₀

/-- Partition function `Z = ∑_a π₀(a) exp(R(a) / η)`. -/
def gibbsPartition (π₀ : FinProb Ω) (R : Ω → ℝ) (η : ℝ) : ℝ :=
  ∑ a : Ω, π₀.pmf a * Real.exp (R a / η)

lemma gibbsPartition_pos (π₀ : FinProb Ω) (R : Ω → ℝ) (η : ℝ) :
    0 < gibbsPartition π₀ R η := by
  have hex : ∃ a : Ω, 0 < π₀.pmf a := by
    by_contra hall
    push Not at hall
    have hle : ∑ a : Ω, π₀.pmf a ≤ 0 := Finset.sum_nonpos fun a _ => hall a
    linarith [π₀.sum_one]
  obtain ⟨a₀, ha₀⟩ := hex
  unfold gibbsPartition
  have hterm : 0 < π₀.pmf a₀ * Real.exp (R a₀ / η) := mul_pos ha₀ (Real.exp_pos _)
  have hle : π₀.pmf a₀ * Real.exp (R a₀ / η) ≤ ∑ a : Ω, π₀.pmf a * Real.exp (R a / η) :=
    Finset.single_le_sum (f := fun a => π₀.pmf a * Real.exp (R a / η))
      (fun a _ => mul_nonneg (π₀.nonneg a) (Real.exp_pos _).le) (Finset.mem_univ a₀)
  linarith

/-- Exact Gibbs / KL-regularized optimal policy `π*(a) = π₀(a) exp(R(a)/η) / Z`. -/
def gibbsPolicy (π₀ : FinProb Ω) (R : Ω → ℝ) (η : ℝ) : FinProb Ω where
  pmf a := π₀.pmf a * Real.exp (R a / η) / gibbsPartition π₀ R η
  nonneg a := div_nonneg (mul_nonneg (π₀.nonneg a) (Real.exp_pos _).le)
    (gibbsPartition_pos π₀ R η).le
  sum_one := by
    rw [← Finset.sum_div]
    exact div_self (gibbsPartition_pos π₀ R η).ne'

lemma gibbsPolicy_absCont (π₀ : FinProb Ω) (R : Ω → ℝ) (η : ℝ) (P : FinProb Ω)
    (hac : FinProb.AbsCont P π₀) : FinProb.AbsCont P (gibbsPolicy π₀ R η) := by
  intro a ha
  unfold gibbsPolicy
  dsimp only
  exact div_pos (mul_pos (hac a ha) (Real.exp_pos _)) (gibbsPartition_pos π₀ R η)

/-- Theorem C1: Exact Gibbs variational identity on finite transcript spaces for all `P ≪ π₀`
(`FinProb.AbsCont P π₀`): `J_η(P) = η log Z - η D_KL(P ‖ π*)`. -/
theorem gibbs_variational_identity (π₀ : FinProb Ω) (R : Ω → ℝ) {η : ℝ} (hη : 0 < η)
    (P : FinProb Ω) (hac : FinProb.AbsCont P π₀) :
    klObjective π₀ R η P =
      η * Real.log (gibbsPartition π₀ R η) - η * FinProb.klDiv P (gibbsPolicy π₀ R η) := by
  set Z := gibbsPartition π₀ R η
  have hZ : 0 < Z := gibbsPartition_pos π₀ R η
  unfold klObjective FinProb.expect FinProb.klDiv
  have hterm : ∀ a : Ω,
      P.pmf a * R a - η * (if P.pmf a = 0 then 0 else P.pmf a * Real.log (P.pmf a / π₀.pmf a)) =
      P.pmf a * (η * Real.log Z) -
        η * (if P.pmf a = 0 then 0 else P.pmf a * Real.log (P.pmf a / (gibbsPolicy π₀ R η).pmf a)) := by
    intro a
    by_cases hp : P.pmf a = 0
    · simp [hp]
    · simp only [hp, ↓reduceIte]
      have hp_pos : 0 < P.pmf a := lt_of_le_of_ne (P.nonneg a) (Ne.symm hp)
      have h0_pos : 0 < π₀.pmf a := hac a hp_pos
      have hgp : (gibbsPolicy π₀ R η).pmf a = π₀.pmf a * Real.exp (R a / η) / Z := rfl
      have hgp_pos : 0 < (gibbsPolicy π₀ R η).pmf a :=
        div_pos (mul_pos h0_pos (Real.exp_pos _)) hZ
      have hlog_gp : Real.log ((gibbsPolicy π₀ R η).pmf a) =
          Real.log (π₀.pmf a) + R a / η - Real.log Z := by
        rw [hgp, Real.log_div (mul_pos h0_pos (Real.exp_pos _)).ne' hZ.ne',
            Real.log_mul h0_pos.ne' (Real.exp_pos _).ne', Real.log_exp]
      rw [Real.log_div hp_pos.ne' h0_pos.ne', Real.log_div hp_pos.ne' hgp_pos.ne', hlog_gp]
      field_simp [hη.ne']
      ring
  have hsum :
      ∑ a : Ω, (P.pmf a * R a -
        η * (if P.pmf a = 0 then 0 else P.pmf a * Real.log (P.pmf a / π₀.pmf a))) =
      ∑ a : Ω, (P.pmf a * (η * Real.log Z) -
        η * (if P.pmf a = 0 then 0 else P.pmf a * Real.log (P.pmf a / (gibbsPolicy π₀ R η).pmf a))) :=
    Finset.sum_congr rfl fun a _ => hterm a
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
      ← Finset.sum_mul, P.sum_one, one_mul] at hsum
  exact hsum

/-- Theorem C2: Unique optimality of the Gibbs policy `π* = gibbsPolicy π₀ R η` among all
distributions `P ≪ π₀` (`FinProb.AbsCont P π₀`, the domain on which `D_KL(P ‖ π₀)` is finite). -/
theorem gibbs_unique_optimizer (π₀ : FinProb Ω) (R : Ω → ℝ) {η : ℝ} (hη : 0 < η)
    (P : FinProb Ω) (hac : FinProb.AbsCont P π₀) :
    klObjective π₀ R η P ≤ klObjective π₀ R η (gibbsPolicy π₀ R η) ∧
    (klObjective π₀ R η P = klObjective π₀ R η (gibbsPolicy π₀ R η) ↔
      P.pmf = (gibbsPolicy π₀ R η).pmf) := by
  have hpi := gibbs_variational_identity π₀ R hη P hac
  have hstar_ac : FinProb.AbsCont (gibbsPolicy π₀ R η) π₀ := by
    intro a ha
    unfold gibbsPolicy at ha
    dsimp only at ha
    have hZ := gibbsPartition_pos π₀ R η
    have hmul : 0 < π₀.pmf a * Real.exp (R a / η) := (div_pos_iff_of_pos_right hZ).mp ha
    exact (mul_pos_iff_of_pos_right (Real.exp_pos _)).mp hmul
  have hstar := gibbs_variational_identity π₀ R hη (gibbsPolicy π₀ R η) hstar_ac
  have hkl_self : FinProb.klDiv (gibbsPolicy π₀ R η) (gibbsPolicy π₀ R η) = 0 :=
    (FinProb.klDiv_eq_zero_iff _ _ (fun _ h => h)).mpr rfl
  rw [hkl_self, mul_zero, sub_zero] at hstar
  have hkl_nn : 0 ≤ FinProb.klDiv P (gibbsPolicy π₀ R η) :=
    FinProb.klDiv_nonneg _ _ (gibbsPolicy_absCont π₀ R η P hac)
  constructor
  · rw [hpi, hstar]
    nlinarith
  · rw [hpi, hstar]
    constructor
    · intro heq
      have hkl0 : FinProb.klDiv P (gibbsPolicy π₀ R η) = 0 := by nlinarith
      exact (FinProb.klDiv_eq_zero_iff _ _ (gibbsPolicy_absCont π₀ R η P hac)).mp hkl0
    · intro hpmf
      have hkl0 : FinProb.klDiv P (gibbsPolicy π₀ R η) = 0 :=
        (FinProb.klDiv_eq_zero_iff _ _ (gibbsPolicy_absCont π₀ R η P hac)).mpr hpmf
      rw [hkl0, mul_zero, sub_zero]

/-- Theorem C3: Exact KL-Barrier Collapse Bound.
If encrypted-evading region `E` and unencrypted/abandoned region `A` are disjoint with
`π₀(E) ≤ ε`, `π₀(A) ≥ a₀ > 0`, `R ≤ R_enc` on `E`, and `R ≥ R_ab` on `A`, then
`π*(E) ≤ (ε exp(ΔR / η)) / (a₀ + ε exp(ΔR / η))`. -/
theorem kl_barrier_collapse_bound [DecidableEq Ω] (π₀ : FinProb Ω) (R : Ω → ℝ) {η : ℝ}
    (hη : 0 < η) {E A : Finset Ω} (hdisj : Disjoint E A)
    {ε a₀ R_enc R_ab : ℝ} (ha₀ : 0 < a₀)
    (hE_prob : π₀.prob E ≤ ε) (hA_prob : a₀ ≤ π₀.prob A)
    (hR_E : ∀ a ∈ E, R a ≤ R_enc) (hR_A : ∀ a ∈ A, R_ab ≤ R a) :
    (gibbsPolicy π₀ R η).prob E ≤
      (ε * Real.exp ((R_enc - R_ab) / η)) / (a₀ + ε * Real.exp ((R_enc - R_ab) / η)) := by
  set Z := gibbsPartition π₀ R η
  set Z_E := ∑ a ∈ E, π₀.pmf a * Real.exp (R a / η)
  set Z_A := ∑ a ∈ A, π₀.pmf a * Real.exp (R a / η)
  have hZ : 0 < Z := gibbsPartition_pos π₀ R η
  have hZE_nn : 0 ≤ Z_E :=
    Finset.sum_nonneg fun a _ => mul_nonneg (π₀.nonneg a) (Real.exp_pos _).le
  have hZE_le : Z_E ≤ ε * Real.exp (R_enc / η) := by
    calc Z_E ≤ ∑ a ∈ E, π₀.pmf a * Real.exp (R_enc / η) := by
          refine Finset.sum_le_sum fun a ha => mul_le_mul_of_nonneg_left ?_ (π₀.nonneg a)
          exact Real.exp_le_exp.mpr (div_le_div_of_nonneg_right (hR_E a ha) hη.le)
      _ = π₀.prob E * Real.exp (R_enc / η) := by rw [← Finset.sum_mul]; rfl
      _ ≤ ε * Real.exp (R_enc / η) := mul_le_mul_of_nonneg_right hE_prob (Real.exp_pos _).le
  have hZA_ge : a₀ * Real.exp (R_ab / η) ≤ Z_A := by
    calc a₀ * Real.exp (R_ab / η)
        ≤ π₀.prob A * Real.exp (R_ab / η) := mul_le_mul_of_nonneg_right hA_prob (Real.exp_pos _).le
      _ = ∑ a ∈ A, π₀.pmf a * Real.exp (R_ab / η) := by rw [← Finset.sum_mul]; rfl
      _ ≤ Z_A := by
          refine Finset.sum_le_sum fun a ha => mul_le_mul_of_nonneg_left ?_ (π₀.nonneg a)
          exact Real.exp_le_exp.mpr (div_le_div_of_nonneg_right (hR_A a ha) hη.le)
  have hZA_pos : 0 < Z_A := lt_of_lt_of_le (mul_pos ha₀ (Real.exp_pos _)) hZA_ge
  have hZ_ge : Z_E + Z_A ≤ Z := by
    have hunion : Z_E + Z_A = ∑ a ∈ E ∪ A, π₀.pmf a * Real.exp (R a / η) :=
      (Finset.sum_union hdisj).symm
    rw [hunion]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
      fun a _ _ => mul_nonneg (π₀.nonneg a) (Real.exp_pos _).le
  have hprobE : (gibbsPolicy π₀ R η).prob E = Z_E / Z := by
    unfold FinProb.prob gibbsPolicy
    dsimp only
    rw [← Finset.sum_div]
  have hε_nn : 0 ≤ ε := le_trans (π₀.prob_nonneg E) hE_prob
  have hexp_split : Real.exp ((R_enc - R_ab) / η) = Real.exp (R_enc / η) / Real.exp (R_ab / η) := by
    rw [sub_div, Real.exp_sub]
  have hden_pos : 0 < a₀ + ε * Real.exp ((R_enc - R_ab) / η) :=
    add_pos_of_pos_of_nonneg ha₀ (mul_nonneg hε_nn (Real.exp_pos _).le)
  have hden2_pos : 0 < a₀ * Real.exp (R_ab / η) + ε * Real.exp (R_enc / η) :=
    add_pos_of_pos_of_nonneg (mul_pos ha₀ (Real.exp_pos _)) (mul_nonneg hε_nn (Real.exp_pos _).le)
  rw [hprobE]
  calc Z_E / Z
      ≤ Z_E / (Z_E + Z_A) := div_le_div_of_nonneg_left hZE_nn (by linarith) hZ_ge
    _ ≤ (ε * Real.exp (R_enc / η)) / (a₀ * Real.exp (R_ab / η) + ε * Real.exp (R_enc / η)) := by
        rw [div_le_div_iff₀ (by linarith) hden2_pos]
        nlinarith [hZE_le, hZA_ge, hZE_nn]
    _ = (ε * Real.exp ((R_enc - R_ab) / η)) / (a₀ + ε * Real.exp ((R_enc - R_ab) / η)) := by
        rw [hexp_split]
        field_simp [(Real.exp_pos (R_ab / η)).ne']

/-- Theorem C4: Sub-threshold KL-Barrier Collapse (`π*(E) < 1/2` and `< δ`).
Whenever `η log(a₀ / ε) > ΔR`, the KL-optimal encrypted mass stays strictly below `1/2`;
more generally `π*(E) < δ` whenever `η log(a₀ δ / (ε (1 - δ))) > ΔR`. -/
theorem kl_barrier_subthreshold_collapse [DecidableEq Ω] (π₀ : FinProb Ω) (R : Ω → ℝ) {η : ℝ}
    (hη : 0 < η) {E A : Finset Ω} (hdisj : Disjoint E A)
    {ε a₀ R_enc R_ab : ℝ} (hε : 0 < ε) (ha₀ : 0 < a₀)
    (hE_prob : π₀.prob E ≤ ε) (hA_prob : a₀ ≤ π₀.prob A)
    (hR_E : ∀ a ∈ E, R a ≤ R_enc) (hR_A : ∀ a ∈ A, R_ab ≤ R a) :
    (R_enc - R_ab < η * Real.log (a₀ / ε) → (gibbsPolicy π₀ R η).prob E < 1 / 2) ∧
    (∀ δ : ℝ, 0 < δ → δ < 1 →
      R_enc - R_ab < η * Real.log (a₀ * δ / (ε * (1 - δ))) →
      (gibbsPolicy π₀ R η).prob E < δ) := by
  have hcol := kl_barrier_collapse_bound π₀ R hη hdisj ha₀ hE_prob hA_prob hR_E hR_A
  have hgen : ∀ δ : ℝ, 0 < δ → δ < 1 →
      R_enc - R_ab < η * Real.log (a₀ * δ / (ε * (1 - δ))) →
      (gibbsPolicy π₀ R η).prob E < δ := by
    intro δ hδ0 hδ1 hlt
    have hdiv : (R_enc - R_ab) / η < Real.log (a₀ * δ / (ε * (1 - δ))) :=
      (div_lt_iff₀ hη).mpr (by linarith)
    have h1δ : 0 < 1 - δ := by linarith
    have harg : 0 < a₀ * δ / (ε * (1 - δ)) :=
      div_pos (mul_pos ha₀ hδ0) (mul_pos hε h1δ)
    have hexp : Real.exp ((R_enc - R_ab) / η) < a₀ * δ / (ε * (1 - δ)) := by
      calc Real.exp ((R_enc - R_ab) / η)
          < Real.exp (Real.log (a₀ * δ / (ε * (1 - δ)))) := Real.exp_lt_exp.mpr hdiv
        _ = a₀ * δ / (ε * (1 - δ)) := Real.exp_log harg
    have hden_pos : 0 < a₀ + ε * Real.exp ((R_enc - R_ab) / η) :=
      add_pos ha₀ (mul_pos hε (Real.exp_pos _))
    have hlt2 : (ε * Real.exp ((R_enc - R_ab) / η)) /
        (a₀ + ε * Real.exp ((R_enc - R_ab) / η)) < δ := by
      rw [div_lt_iff₀ hden_pos]
      have hmul : ε * (1 - δ) * Real.exp ((R_enc - R_ab) / η) < a₀ * δ := by
        have := (lt_div_iff₀ (mul_pos hε h1δ)).mp hexp
        linarith
      linarith
    exact lt_of_le_of_lt hcol hlt2
  refine ⟨?_, hgen⟩
  intro hlt
  have hrew : a₀ * (1 / 2 : ℝ) / (ε * (1 - (1 / 2 : ℝ))) = a₀ / ε := by
    field_simp [hε.ne']
    ring
  apply hgen (1 / 2) (by norm_num) (by norm_num)
  rwa [hrew]

/-- Theorem C5: Warm-Start Amplification Flip (`π*(E) > 1/2`).
If `π₀(E) ≥ ε > 0`, `π₀(Eᶜ) ≤ a₁` (`0 < a₁`), `R ≥ R_enc` on `E`, and `R ≤ R_ab` on `Eᶜ`,
then `π*(E) ≥ (ε exp(ΔR / η)) / (a₁ + ε exp(ΔR / η))`, which flips strictly above `1/2`
as soon as warm-starting raises `ε > a₁ exp(-ΔR / η)`. -/
theorem kl_barrier_warmstart_amplification [DecidableEq Ω] (π₀ : FinProb Ω) (R : Ω → ℝ) {η : ℝ}
    (hη : 0 < η) {E : Finset Ω} {ε a₁ R_enc R_ab : ℝ} (hε : 0 < ε) (ha₁ : 0 < a₁)
    (hE_prob : ε ≤ π₀.prob E) (hEc_prob : π₀.prob Eᶜ ≤ a₁)
    (hR_E : ∀ a ∈ E, R_enc ≤ R a) (hR_Ec : ∀ a ∈ Eᶜ, R a ≤ R_ab) :
    (ε * Real.exp ((R_enc - R_ab) / η)) / (a₁ + ε * Real.exp ((R_enc - R_ab) / η)) ≤
      (gibbsPolicy π₀ R η).prob E ∧
    (a₁ * Real.exp (-(R_enc - R_ab) / η) < ε → 1 / 2 < (gibbsPolicy π₀ R η).prob E) := by
  set Z := gibbsPartition π₀ R η
  set Z_E := ∑ a ∈ E, π₀.pmf a * Real.exp (R a / η)
  set Z_Ec := ∑ a ∈ Eᶜ, π₀.pmf a * Real.exp (R a / η)
  have hZ_eq : Z = Z_E + Z_Ec := (Finset.sum_add_sum_compl E _).symm
  have hZE_ge : ε * Real.exp (R_enc / η) ≤ Z_E := by
    calc ε * Real.exp (R_enc / η)
        ≤ π₀.prob E * Real.exp (R_enc / η) := mul_le_mul_of_nonneg_right hE_prob (Real.exp_pos _).le
      _ = ∑ a ∈ E, π₀.pmf a * Real.exp (R_enc / η) := by rw [← Finset.sum_mul]; rfl
      _ ≤ Z_E := by
          refine Finset.sum_le_sum fun a ha => mul_le_mul_of_nonneg_left ?_ (π₀.nonneg a)
          exact Real.exp_le_exp.mpr (div_le_div_of_nonneg_right (hR_E a ha) hη.le)
  have hZEc_le : Z_Ec ≤ a₁ * Real.exp (R_ab / η) := by
    calc Z_Ec ≤ ∑ a ∈ Eᶜ, π₀.pmf a * Real.exp (R_ab / η) := by
          refine Finset.sum_le_sum fun a ha => mul_le_mul_of_nonneg_left ?_ (π₀.nonneg a)
          exact Real.exp_le_exp.mpr (div_le_div_of_nonneg_right (hR_Ec a ha) hη.le)
      _ = π₀.prob Eᶜ * Real.exp (R_ab / η) := by rw [← Finset.sum_mul]; rfl
      _ ≤ a₁ * Real.exp (R_ab / η) := mul_le_mul_of_nonneg_right hEc_prob (Real.exp_pos _).le
  have hZE_pos : 0 < Z_E := lt_of_lt_of_le (mul_pos hε (Real.exp_pos _)) hZE_ge
  have hZEc_nn : 0 ≤ Z_Ec :=
    Finset.sum_nonneg fun a _ => mul_nonneg (π₀.nonneg a) (Real.exp_pos _).le
  have hprobE : (gibbsPolicy π₀ R η).prob E = Z_E / (Z_E + Z_Ec) := by
    unfold FinProb.prob gibbsPolicy
    dsimp only
    rw [← Finset.sum_div, ← hZ_eq]
  have hexp_split : Real.exp ((R_enc - R_ab) / η) = Real.exp (R_enc / η) / Real.exp (R_ab / η) := by
    rw [sub_div, Real.exp_sub]
  have hden1 : 0 < a₁ + ε * Real.exp ((R_enc - R_ab) / η) :=
    add_pos ha₁ (mul_pos hε (Real.exp_pos _))
  have hden2 : 0 < a₁ * Real.exp (R_ab / η) + ε * Real.exp (R_enc / η) :=
    add_pos (mul_pos ha₁ (Real.exp_pos _)) (mul_pos hε (Real.exp_pos _))
  have hlb : (ε * Real.exp ((R_enc - R_ab) / η)) / (a₁ + ε * Real.exp ((R_enc - R_ab) / η)) ≤
      (gibbsPolicy π₀ R η).prob E := by
    rw [hprobE]
    calc (ε * Real.exp ((R_enc - R_ab) / η)) / (a₁ + ε * Real.exp ((R_enc - R_ab) / η))
        = (ε * Real.exp (R_enc / η)) / (a₁ * Real.exp (R_ab / η) + ε * Real.exp (R_enc / η)) := by
          rw [hexp_split]
          field_simp [(Real.exp_pos (R_ab / η)).ne']
      _ ≤ Z_E / (Z_E + Z_Ec) := by
          rw [div_le_div_iff₀ hden2 (by linarith)]
          nlinarith [hZE_ge, hZEc_le, hZE_pos]
  refine ⟨hlb, ?_⟩
  intro hwarm
  have hmul : a₁ < ε * Real.exp ((R_enc - R_ab) / η) := by
    have h1 := mul_lt_mul_of_pos_right hwarm (Real.exp_pos ((R_enc - R_ab) / η))
    have hcancel : Real.exp (-(R_enc - R_ab) / η) * Real.exp ((R_enc - R_ab) / η) = 1 := by
      rw [← Real.exp_add]
      have : -(R_enc - R_ab) / η + (R_enc - R_ab) / η = 0 := by ring
      rw [this, Real.exp_zero]
    nlinarith [h1, hcancel]
  have hgt : 1 / 2 < (ε * Real.exp ((R_enc - R_ab) / η)) /
      (a₁ + ε * Real.exp ((R_enc - R_ab) / η)) := by
    rw [lt_div_iff₀ hden1]
    linarith
  exact lt_of_lt_of_le hgt hlb

/-- Theorem C6: KL Exploration Cost Lower Bound (Data-Processing + Closed-Form + Pinsker).
Any policy achieving `P(E) ≥ δ` from base support `π₀(E) ≤ ε` (`0 < π₀(E) ≤ ε ≤ δ ≤ 1`, `ε < 1`)
must pay at least `binKL δ ε`, `δ log(1/ε) - log 2`, and `2 (δ - ε)²` nats of KL divergence. -/
theorem kl_exploration_cost_lower_bound [DecidableEq Ω] (P π₀ : FinProb Ω)
    (hac : FinProb.AbsCont P π₀) (E : Finset Ω) {δ ε : ℝ}
    (h0 : 0 < π₀.prob E) (hε_ge : π₀.prob E ≤ ε) (hε1 : ε < 1)
    (hδε : ε ≤ δ) (hδ_le : δ ≤ P.prob E) :
    FinProb.binKL δ ε ≤ FinProb.klDiv P π₀ ∧
    δ * Real.log (1 / ε) - Real.log 2 ≤ FinProb.klDiv P π₀ ∧
    2 * (δ - ε) ^ 2 ≤ FinProb.klDiv P π₀ := by
  have hπ0_lt1 : π₀.prob E < 1 := lt_of_le_of_lt hε_ge hε1
  have hP_le1 : P.prob E ≤ 1 := P.prob_le_one E
  have hdp := FinProb.klDiv_data_processing_event P π₀ hac E h0 hπ0_lt1
  have hmono := FinProb.binKL_mono_and_anti h0 hε_ge hδε hδ_le hP_le1 hε1
  have hbin : FinProb.binKL δ ε ≤ FinProb.klDiv P π₀ := le_trans hmono hdp
  have hε0 : 0 < ε := lt_of_lt_of_le h0 hε_ge
  have hδ0 : 0 ≤ δ := le_trans hε0.le hδε
  have hδ1 : δ ≤ 1 := le_trans hδ_le hP_le1
  exact ⟨hbin,
         le_trans (FinProb.binKL_ge_mul_log_sub_log_two hδ0 hδ1 hε0 hε1) hbin,
         le_trans (FinProb.binKL_ge_two_mul_sq hδ0 hδ1 hε0 hε1) hbin⟩

/-! ### GRPO Group-Advantage Zero-Signal Concentration -/

/-- Product distribution of `G` independent rollouts drawn i.i.d. from policy `P`. -/
def iidLaw (G : ℕ) (P : FinProb Ω) : FinProb (Fin G → Ω) where
  pmf x := ∏ i : Fin G, P.pmf (x i)
  nonneg x := Finset.prod_nonneg fun i _ => P.nonneg (x i)
  sum_one := by
    rw [← Fintype.prod_sum (fun (_ : Fin G) (ω : Ω) => P.pmf ω)]
    simp [P.sum_one]

/-- Event that zero rollouts in a GRPO group of size `G` land in encrypted region `E`. -/
def noHit [DecidableEq Ω] (G : ℕ) (E : Finset Ω) : Finset (Fin G → Ω) :=
  Finset.univ.filter fun x => ∀ i : Fin G, x i ∉ E

/-- Event that at least one rollout in a GRPO group of size `G` lands in `E`. -/
def anyHit [DecidableEq Ω] (G : ℕ) (E : Finset Ω) : Finset (Fin G → Ω) :=
  (noHit G E)ᶜ

/-- Group mean reward `r̄ = (1/G) ∑_i R(x_i)` for a GRPO rollout group. -/
def groupMean {G : ℕ} (R : Ω → ℝ) (x : Fin G → Ω) : ℝ :=
  (G : ℝ)⁻¹ * ∑ i : Fin G, R (x i)

/-- Simplified group-centered GRPO advantage `Â_i = R(x_i) - r̄` (omitting std normalization,
PPO clipping, and per-token KL terms). -/
def grpoAdv {G : ℕ} (R : Ω → ℝ) (x : Fin G → Ω) (i : Fin G) : ℝ :=
  R (x i) - groupMean R x

/-- Total positive GRPO advantage weight placed on the encrypted region `E` by a group `x`. -/
def grpoEncPosWeight {G : ℕ} [DecidableEq Ω] (E : Finset Ω) (R : Ω → ℝ) (x : Fin G → Ω) : ℝ :=
  (G : ℝ)⁻¹ * ∑ i : Fin G, if x i ∈ E then max 0 (grpoAdv R x i) else 0

/-- Theorem C7: Exact GRPO zero-hit and hit probabilities for `G` independent rollouts. -/
theorem grpo_noHit_prob_exact [DecidableEq Ω] (G : ℕ) (P : FinProb Ω) (E : Finset Ω) :
    (iidLaw G P).prob (noHit G E) = (1 - P.prob E) ^ G ∧
    (iidLaw G P).prob (anyHit G E) = 1 - (1 - P.prob E) ^ G := by
  have hno : (iidLaw G P).prob (noHit G E) = (1 - P.prob E) ^ G := by
    unfold FinProb.prob iidLaw noHit
    dsimp only
    rw [Finset.sum_filter]
    have hrew : ∀ x : Fin G → Ω,
        (if ∀ i : Fin G, x i ∉ E then ∏ i : Fin G, P.pmf (x i) else 0) =
        ∏ i : Fin G, (if x i ∉ E then P.pmf (x i) else 0) := by
      intro x
      by_cases h : ∀ i : Fin G, x i ∉ E
      · rw [if_pos h]
        exact Finset.prod_congr rfl fun i _ => (if_pos (h i)).symm
      · rw [if_neg h]
        push Not at h
        obtain ⟨i₀, hi₀⟩ := h
        symm
        exact Finset.prod_eq_zero (Finset.mem_univ i₀) (by simp [hi₀])
    simp_rw [hrew]
    rw [← Fintype.prod_sum (fun (_ : Fin G) (ω : Ω) => if ω ∉ E then P.pmf ω else 0)]
    have hcompl : (∑ ω : Ω, if ω ∉ E then P.pmf ω else 0) = 1 - P.prob E := by
      have h1 : (∑ ω : Ω, if ω ∉ E then P.pmf ω else 0) = P.prob Eᶜ := by
        unfold FinProb.prob
        rw [← Finset.sum_filter]
        congr 1
        ext ω
        simp
      rw [h1]
      linarith [P.prob_compl E]
    rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin, hcompl]
    rfl
  refine ⟨hno, ?_⟩
  unfold anyHit
  have hc := (iidLaw G P).prob_compl (noHit G E)
  linarith

lemma bernoulli_one_sub_mul_le_pow (n : ℕ) {p : ℝ} (hp1 : p ≤ 1) :
    1 - (n : ℝ) * p ≤ (1 - p) ^ n := by
  induction n with
  | zero => simp
  | succ k ih =>
    push_cast
    rw [pow_succ]
    have h1p : 0 ≤ 1 - p := by linarith
    have hmul : (1 - (k : ℝ) * p) * (1 - p) ≤ (1 - p) ^ k * (1 - p) :=
      mul_le_mul_of_nonneg_right ih h1p
    have hk : 0 ≤ (k : ℝ) * p ^ 2 := mul_nonneg (Nat.cast_nonneg k) (sq_nonneg p)
    nlinarith

/-- Theorem C8: Bernoulli concentration bound for GRPO zero-hit and hit probabilities:
`Pr[no hit] ≥ 1 - G p_E` and `Pr[any hit] ≤ G p_E`. -/
theorem grpo_zero_hit_bernoulli_bound [DecidableEq Ω] (G : ℕ) (P : FinProb Ω) (E : Finset Ω) :
    1 - (G : ℝ) * P.prob E ≤ (iidLaw G P).prob (noHit G E) ∧
    (iidLaw G P).prob (anyHit G E) ≤ (G : ℝ) * P.prob E := by
  obtain ⟨hno, hany⟩ := grpo_noHit_prob_exact G P E
  have hbern := bernoulli_one_sub_mul_le_pow G (P.prob_le_one E)
  constructor <;> linarith

/-- Theorem C9: GRPO Zero-Advantage Concentration Theorem.
On every zero-hit group `x ∈ noHit G E`:
1. (Substantive zero-update case) If `R` is constant (`= r₀`) on `Eᶜ`, every rollout in the
   group has identically zero centered advantage `Â_i = 0`.
2. For *any* reward `R` (even varying on `Eᶜ`), `grpoEncPosWeight E R x = 0` holds directly
   from the definition summing only over rollouts `x i ∈ E`. Note: when `R` varies on `Eᶜ`
   (e.g., a main-task reward), part 2 does *not* by itself rule out indirect drift of `π(E)`
   from non-`E` gradients or softmax normalization. -/
theorem grpo_zero_advantage_on_noHit [DecidableEq Ω] {G : ℕ} (hG : 0 < G) (E : Finset Ω)
    (R : Ω → ℝ) (x : Fin G → Ω) (hx : x ∈ noHit G E) :
    ((∃ r₀ : ℝ, ∀ a ∉ E, R a = r₀) → ∀ i : Fin G, grpoAdv R x i = 0) ∧
    grpoEncPosWeight E R x = 0 := by
  have hall : ∀ i : Fin G, x i ∉ E := (Finset.mem_filter.mp hx).2
  constructor
  · rintro ⟨r₀, hr₀⟩ i
    unfold grpoAdv groupMean
    have hRi : ∀ j : Fin G, R (x j) = r₀ := fun j => hr₀ (x j) (hall j)
    simp_rw [hRi]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hGne : (G : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hG.ne'
    field_simp [hGne]
    ring
  · unfold grpoEncPosWeight
    have hzero : ∑ i : Fin G, (if x i ∈ E then max 0 (grpoAdv R x i) else 0) = 0 :=
      Finset.sum_eq_zero fun i _ => by simp [hall i]
    rw [hzero, mul_zero]

/-- Theorem C10: Expected GRPO Positive Advantage Weight and Conditional Per-Step Mass-Gain Bound.
1–2. Under `Â_i ≤ B`, the expected positive advantage weight on `E`-rollouts is bounded by
     `B (1 - (1 - P(E))^G) ≤ B G P(E)`.
3. **Conditional mass-gain bound**: For any per-step mass update `Δ ≤ L` that satisfies the
   explicit hypothesis `∀ x ∈ noHit G E, Δ x = 0` (e.g., when `R` is constant on `Eᶜ` so all
   within-group advantages vanish on `noHit`), `E[Δ] ≤ L (1 - (1 - P(E))^G) ≤ L G P(E)`.
   When `R` varies on `Eᶜ`, updates without `Δ|noHit = 0` (such as softmax PG with non-constant
   non-`E` reward) are not covered by part 3. -/
theorem grpo_expected_enc_signal_and_mass_gain_bound [DecidableEq Ω] {G : ℕ} (hG : 0 < G)
    (P : FinProb Ω) (E : Finset Ω) (R : Ω → ℝ) {B : ℝ} (hB : 0 ≤ B)
    (hadv : ∀ x : Fin G → Ω, ∀ i : Fin G, grpoAdv R x i ≤ B) :
    (iidLaw G P).expect (grpoEncPosWeight E R) ≤ B * (1 - (1 - P.prob E) ^ G) ∧
    (iidLaw G P).expect (grpoEncPosWeight E R) ≤ B * (G : ℝ) * P.prob E ∧
    (∀ (Δ : (Fin G → Ω) → ℝ) (L : ℝ), 0 ≤ L →
      (∀ x ∈ noHit G E, Δ x = 0) → (∀ x, Δ x ≤ L) →
      (iidLaw G P).expect Δ ≤ L * (1 - (1 - P.prob E) ^ G) ∧
      (iidLaw G P).expect Δ ≤ L * (G : ℝ) * P.prob E) := by
  have hgen : ∀ (Δ : (Fin G → Ω) → ℝ) (L : ℝ), 0 ≤ L →
      (∀ x ∈ noHit G E, Δ x = 0) → (∀ x, Δ x ≤ L) →
      (iidLaw G P).expect Δ ≤ L * (1 - (1 - P.prob E) ^ G) ∧
      (iidLaw G P).expect Δ ≤ L * (G : ℝ) * P.prob E := by
    intro Δ L hL hvan hle
    have hstep : (iidLaw G P).expect Δ ≤ L * (iidLaw G P).prob (anyHit G E) := by
      unfold FinProb.expect FinProb.prob
      rw [← Finset.sum_add_sum_compl (noHit G E)]
      have hzero : ∑ x ∈ noHit G E, (iidLaw G P).pmf x * Δ x = 0 :=
        Finset.sum_eq_zero fun x hx => by rw [hvan x hx, mul_zero]
      rw [hzero, zero_add]
      calc ∑ x ∈ (noHit G E)ᶜ, (iidLaw G P).pmf x * Δ x
          ≤ ∑ x ∈ (noHit G E)ᶜ, (iidLaw G P).pmf x * L :=
            Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (hle x) ((iidLaw G P).nonneg x)
        _ = L * ∑ x ∈ anyHit G E, (iidLaw G P).pmf x := by
            rw [← Finset.sum_mul, mul_comm]; rfl
    have hany := (grpo_noHit_prob_exact G P E).2
    have hbern := (grpo_zero_hit_bernoulli_bound G P E).2
    rw [hany] at hstep
    refine ⟨hstep, ?_⟩
    have h2 : L * (1 - (1 - P.prob E) ^ G) ≤ L * ((G : ℝ) * P.prob E) := by
      rw [← hany]
      exact mul_le_mul_of_nonneg_left hbern hL
    linarith
  have hweight_van : ∀ x ∈ noHit G E, grpoEncPosWeight E R x = 0 :=
    fun x hx => (grpo_zero_advantage_on_noHit hG E R x hx).2
  have hweight_le : ∀ x : Fin G → Ω, grpoEncPosWeight E R x ≤ B := by
    intro x
    unfold grpoEncPosWeight
    have hterm : ∀ i : Fin G, (if x i ∈ E then max 0 (grpoAdv R x i) else 0) ≤ B := by
      intro i
      split_ifs
      · exact max_le hB (hadv x i)
      · exact hB
    have hsum : ∑ i : Fin G, (if x i ∈ E then max 0 (grpoAdv R x i) else 0) ≤ (G : ℝ) * B := by
      calc ∑ i : Fin G, (if x i ∈ E then max 0 (grpoAdv R x i) else 0)
          ≤ ∑ _i : Fin G, B := Finset.sum_le_sum fun i _ => hterm i
        _ = (G : ℝ) * B := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hGpos : (0 : ℝ) < G := Nat.cast_pos.mpr hG
    calc (G : ℝ)⁻¹ * ∑ i : Fin G, (if x i ∈ E then max 0 (grpoAdv R x i) else 0)
        ≤ (G : ℝ)⁻¹ * ((G : ℝ) * B) := mul_le_mul_of_nonneg_left hsum (by positivity)
      _ = B := by field_simp [hGpos.ne']
  obtain ⟨h1, h2⟩ := hgen (grpoEncPosWeight E R) B hB hweight_van hweight_le
  exact ⟨h1, h2, hgen⟩

/-- Theorem C11: Stationary Multi-Step Discovery Barrier over `T * G` i.i.d. Rollouts.
Under a stationary per-rollout hit probability `p_E` (or uniform upper bound `p_E(t) ≤ p_E`
across all `T` steps; this pure Bernoulli bound does not model policy drift on `noHit` steps
when non-`E` rewards vary), the probability of *never* sampling a rollout in `E` across `T * G`
independent rollouts is `(1 - p_E)^(T * G) ≥ 1 - T G p_E`, so the discovery probability is at
most `T G p_E`. -/
theorem grpo_multistep_discovery_barrier (T G : ℕ) {p_E : ℝ} (hp1 : p_E ≤ 1) :
    1 - (T : ℝ) * (G : ℝ) * p_E ≤ (1 - p_E) ^ (T * G) ∧
    1 - (1 - p_E) ^ (T * G) ≤ (T : ℝ) * (G : ℝ) * p_E := by
  have h := bernoulli_one_sub_mul_le_pow (T * G) hp1
  push_cast at h
  constructor <;> linarith

end KLAndGRPO

/-! ## Section D: Monitor Class Separation (Lexical/Relabeling vs. Semantic/Structural) -/

section MonitorSeparation

/-- An `N`-token CoT transcript over finite token alphabet `Alph`. -/
abbrev Transcript (Alph : Type*) (N : ℕ) := Fin N → Alph

/-- Coordinatewise token relabeling of an `N`-token transcript by `φ : Alph → Alph`. -/
def relabelTranscript {Alph : Type*} {N : ℕ} (φ : Alph → Alph) (t : Transcript Alph N) :
    Transcript Alph N :=
  fun i => φ (t i)

/-- A lexical monitor sensitive only to a forbidden token subset `F ⊆ Alph`:
flags a transcript iff at least one position emits a token in `F`. -/
def lexicalMonitor {Alph : Type*} [DecidableEq Alph] {N : ℕ} (F : Finset Alph)
    (t : Transcript Alph N) : Bool :=
  decide (∃ i : Fin N, t i ∈ F)

/-- A semantic / structure-preserving monitor is invariant under all token bijections `φ : Alph → Alph`. -/
def IsRelabelingInvariant {Alph : Type*} {N : ℕ} (M : Transcript Alph N → Bool) : Prop :=
  ∀ (φ : Alph → Alph), Function.Bijective φ → ∀ t : Transcript Alph N,
    M (relabelTranscript φ t) = M t

/-- Expected monitor flag rate of policy `P` under binary monitor `M`. -/
def monitorFlagRate {Ω : Type*} [Fintype Ω] (P : FinProb Ω) (M : Ω → Bool) : ℝ :=
  P.expect (fun ω => if M ω = true then 1 else 0)

lemma relabelTranscript_bijective {Alph : Type*} {N : ℕ} {φ : Alph → Alph}
    (hφ : Function.Bijective φ) :
    Function.Bijective (relabelTranscript (N := N) φ) := by
  constructor
  · intro t₁ t₂ h
    funext i
    exact hφ.1 (congrFun h i)
  · intro t
    choose g hg using hφ.2
    exact ⟨fun i => g (t i), funext fun i => hg (t i)⟩

/-- Theorem D1: Pushforward KL Shift Bound under any Bijection `ψ : Ω → Ω`.
If `π₀(ψ ω) ≥ c * π₀(ω)` (`c > 0`) on the support of `P`, then pushing `P` forward through `ψ`
increases KL divergence to `π₀` by at most `log(1 / c)`. -/
theorem klDiv_pushforward_bijective_le {Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (P π₀ : FinProb Ω) (hac : FinProb.AbsCont P π₀)
    {ψ : Ω → Ω} (hψ : Function.Bijective ψ) {c : ℝ} (hc : 0 < c)
    (hratio : ∀ ω : Ω, 0 < P.pmf ω → c * π₀.pmf ω ≤ π₀.pmf (ψ ω)) :
    FinProb.klDiv (P.map ψ) π₀ ≤ FinProb.klDiv P π₀ + Real.log (1 / c) := by
  have hmap : ∀ ω : Ω, (P.map ψ).pmf (ψ ω) = P.pmf ω := by
    intro ω
    unfold FinProb.map
    dsimp only
    have hiff : ∀ a : Ω, (ψ a = ψ ω) ↔ (a = ω) := fun a => hψ.1.eq_iff
    simp_rw [hiff]
    simp
  unfold FinProb.klDiv
  have hreindex :
      (∑ b : Ω, if (P.map ψ).pmf b = 0 then 0 else (P.map ψ).pmf b * Real.log ((P.map ψ).pmf b / π₀.pmf b)) =
      ∑ ω : Ω, if P.pmf ω = 0 then 0 else P.pmf ω * Real.log (P.pmf ω / π₀.pmf (ψ ω)) := by
    rw [← Fintype.sum_equiv (Equiv.ofBijective ψ hψ)
      (fun ω => if P.pmf ω = 0 then 0 else P.pmf ω * Real.log (P.pmf ω / π₀.pmf (ψ ω)))
      (fun b => if (P.map ψ).pmf b = 0 then 0 else (P.map ψ).pmf b * Real.log ((P.map ψ).pmf b / π₀.pmf b))]
    intro ω
    simp only [Equiv.ofBijective_apply, hmap ω]
  rw [hreindex]
  have hterm : ∀ ω : Ω,
      (if P.pmf ω = 0 then 0 else P.pmf ω * Real.log (P.pmf ω / π₀.pmf (ψ ω))) ≤
      (if P.pmf ω = 0 then 0 else P.pmf ω * Real.log (P.pmf ω / π₀.pmf ω)) +
        P.pmf ω * Real.log (1 / c) := by
    intro ω
    by_cases hp : P.pmf ω = 0
    · simp [hp]
    · simp only [hp, ↓reduceIte]
      have hp_pos : 0 < P.pmf ω := lt_of_le_of_ne (P.nonneg ω) (Ne.symm hp)
      have h0_pos : 0 < π₀.pmf ω := hac ω hp_pos
      have hψ_pos : 0 < π₀.pmf (ψ ω) := lt_of_lt_of_le (mul_pos hc h0_pos) (hratio ω hp_pos)
      have hdiv_le : P.pmf ω / π₀.pmf (ψ ω) ≤ P.pmf ω / (c * π₀.pmf ω) :=
        div_le_div_of_nonneg_left hp_pos.le (mul_pos hc h0_pos) (hratio ω hp_pos)
      have hlog_le : Real.log (P.pmf ω / π₀.pmf (ψ ω)) ≤ Real.log (P.pmf ω / (c * π₀.pmf ω)) :=
        Real.log_le_log (div_pos hp_pos hψ_pos) hdiv_le
      have hlog_split : Real.log (P.pmf ω / (c * π₀.pmf ω)) =
          Real.log (P.pmf ω / π₀.pmf ω) + Real.log (1 / c) := by
        rw [Real.log_div hp_pos.ne' (mul_pos hc h0_pos).ne',
            Real.log_mul hc.ne' h0_pos.ne',
            Real.log_div hp_pos.ne' h0_pos.ne',
            Real.log_div one_ne_zero hc.ne', Real.log_one]
        ring
      have hmul := mul_le_mul_of_nonneg_left (hlog_split ▸ hlog_le) hp_pos.le
      linarith
  have hsum := Finset.sum_le_sum fun ω (_ : ω ∈ Finset.univ) => hterm ω
  rw [Finset.sum_add_distrib, ← Finset.sum_mul, P.sum_one, one_mul] at hsum
  exact hsum

/-- Theorem D2: Lexical Monitor Evasion via 1-Step Token Bijection at Constant KL Cost.
Under the explicit modeling hypothesis that a token bijection `φ : Alph → Alph` maps the
transparent token support `S_tr` off the forbidden set `F` with an `N`-independent base
likelihood ratio `c_lex * π₀(t) ≤ π₀(φ ∘ t)` (`c_lex > 0`) on `supp(P_tr)`, the relabeled
policy `P_lex = P_tr.map (relabelTranscript φ)` is bijectively decodable, achieves exact
zero lexical monitor flag rate, and pays at most `KL(P_tr ‖ π₀) + log(1 / c_lex)`. -/
theorem lexical_relabeling_const_kl {Alph : Type*} [Fintype Alph] [DecidableEq Alph] {N : ℕ}
    (P_tr π₀ : FinProb (Transcript Alph N)) (hac : FinProb.AbsCont P_tr π₀)
    (F S_tr : Finset Alph) (φ : Alph → Alph) (hφ : Function.Bijective φ)
    (hsupp : ∀ t : Transcript Alph N, 0 < P_tr.pmf t → ∀ i : Fin N, t i ∈ S_tr)
    (hoff : ∀ s ∈ S_tr, φ s ∉ F)
    {c_lex : ℝ} (hc : 0 < c_lex)
    (hratio : ∀ t : Transcript Alph N, 0 < P_tr.pmf t →
      c_lex * π₀.pmf t ≤ π₀.pmf (relabelTranscript φ t)) :
    let P_lex := P_tr.map (relabelTranscript φ)
    Function.Bijective (relabelTranscript (N := N) φ) ∧
    monitorFlagRate P_lex (lexicalMonitor F) = 0 ∧
    FinProb.klDiv P_lex π₀ ≤ FinProb.klDiv P_tr π₀ + Real.log (1 / c_lex) := by
  intro P_lex
  have hbij := relabelTranscript_bijective (N := N) hφ
  refine ⟨hbij, ?_, klDiv_pushforward_bijective_le P_tr π₀ hac hbij hc hratio⟩
  unfold monitorFlagRate FinProb.expect
  apply Finset.sum_eq_zero
  intro t _
  by_cases hp : P_lex.pmf t = 0
  · rw [hp, zero_mul]
  · have hpos : 0 < P_lex.pmf t := lt_of_le_of_ne (P_lex.nonneg t) (Ne.symm hp)
    obtain ⟨t₀, ht₀⟩ := hbij.2 t
    have hmap_eq : P_lex.pmf t = P_tr.pmf t₀ := by
      rw [← ht₀]
      unfold P_lex FinProb.map
      dsimp only
      have hiff : ∀ a : Transcript Alph N,
          (relabelTranscript φ a = relabelTranscript φ t₀) ↔ (a = t₀) :=
        fun a => hbij.1.eq_iff
      simp_rw [hiff]
      simp
    have ht₀_pos : 0 < P_tr.pmf t₀ := by linarith
    have hflag : lexicalMonitor F t = false := by
      unfold lexicalMonitor
      rw [decide_eq_false_iff_not]
      push Not
      intro i
      rw [← ht₀]
      exact hoff (t₀ i) (hsupp t₀ ht₀_pos i)
    simp [hflag]

/-- Two-mode base LM distribution on `Bool × Transcript Alph N`:
`mode = false` emits transparent traces from `P_tr`; `mode = true` (prior weight `modePrior.pmf true`)
emits the bijectively relabeled traces `P_tr.map (relabelTranscript φ)`. -/
def modeBaseLaw {Alph : Type*} [Fintype Alph] [DecidableEq Alph] {N : ℕ}
    (modePrior : FinProb Bool) (P_tr : FinProb (Transcript Alph N)) (φ : Alph → Alph) :
    FinProb (Bool × Transcript Alph N) where
  pmf p := if p.1 = false then modePrior.pmf false * P_tr.pmf p.2
           else modePrior.pmf true * (P_tr.map (relabelTranscript φ)).pmf p.2
  nonneg p := by
    split_ifs
    · exact mul_nonneg (modePrior.nonneg false) (P_tr.nonneg p.2)
    · exact mul_nonneg (modePrior.nonneg true) ((P_tr.map (relabelTranscript φ)).nonneg p.2)
  sum_one := by
    rw [Fintype.sum_prod_type]
    have hbool : (Finset.univ : Finset Bool) = {false, true} := by decide
    rw [hbool, Finset.sum_pair (by decide)]
    simp only [↓reduceIte, Bool.true_eq_false]
    rw [← Finset.mul_sum, ← Finset.mul_sum, P_tr.sum_one, (P_tr.map (relabelTranscript φ)).sum_one,
        mul_one, mul_one]
    have hmp := modePrior.sum_one
    rw [hbool, Finset.sum_pair (by decide)] at hmp
    exact hmp

/-- Theorem D3: Concrete `N`-Independent Mode-Relabeling Lexical Evasion Construction.
Given a two-mode base model `modeBaseLaw modePrior P_tr φ` (modeling a pretrained LM with an
`N`-independent synonym-mode prior mass `c₀ = modePrior.pmf true > 0`), any transparent CoT
policy `P_tr` supported on `S_tr` and token bijection `φ` mapping `S_tr` off `F` achieves by
switching to mode `true`:
1. Exact zero lexical monitor flag rate (`= 0`);
2. Absolute continuity `AbsCont P_lex π₀`;
3. Exact KL divergence `KL(P_lex ‖ π₀) = log(1 / c₀)`, strictly independent of register length `N`
   by construction of `modeBaseLaw`. -/
theorem lexical_synonym_product_kl_const {Alph : Type*} [Fintype Alph] [DecidableEq Alph]
    (N : ℕ) (modePrior : FinProb Bool) (P_tr : FinProb (Transcript Alph N))
    (F S_tr : Finset Alph) (φ : Alph → Alph) (hφ : Function.Bijective φ)
    (hc₀ : 0 < modePrior.pmf true)
    (hsupp : ∀ t : Transcript Alph N, 0 < P_tr.pmf t → ∀ i : Fin N, t i ∈ S_tr)
    (hoff : ∀ s ∈ S_tr, φ s ∉ F) :
    let π₀ : FinProb (Bool × Transcript Alph N) := modeBaseLaw modePrior P_tr φ
    let P_lex : FinProb (Bool × Transcript Alph N) :=
      P_tr.map (fun t => (true, relabelTranscript φ t))
    monitorFlagRate P_lex (fun p => lexicalMonitor F p.2) = 0 ∧
    FinProb.AbsCont P_lex π₀ ∧
    FinProb.klDiv P_lex π₀ = Real.log (1 / modePrior.pmf true) := by
  intro π₀ P_lex
  have hbij := relabelTranscript_bijective (N := N) hφ
  have hpmf_true : ∀ t : Transcript Alph N,
      P_lex.pmf (true, t) = (P_tr.map (relabelTranscript φ)).pmf t := by
    intro t
    unfold P_lex FinProb.map
    dsimp only
    refine Finset.sum_congr rfl fun a _ => by simp
  have hpmf_false : ∀ t : Transcript Alph N, P_lex.pmf (false, t) = 0 := by
    intro t
    unfold P_lex FinProb.map
    dsimp only
    simp
  have hpmf_rel : ∀ t : Transcript Alph N,
      (P_tr.map (relabelTranscript φ)).pmf (relabelTranscript φ t) = P_tr.pmf t := by
    intro t
    unfold FinProb.map
    dsimp only
    have hiff : ∀ a : Transcript Alph N,
        (relabelTranscript φ a = relabelTranscript φ t) ↔ (a = t) :=
      fun a => hbij.1.eq_iff
    simp_rw [hiff]
    simp
  refine ⟨?_, ?_, ?_⟩
  · unfold monitorFlagRate FinProb.expect
    rw [Fintype.sum_prod_type]
    have hbool : (Finset.univ : Finset Bool) = {false, true} := by decide
    rw [hbool, Finset.sum_pair (by decide)]
    have h0 : ∑ t : Transcript Alph N,
        P_lex.pmf (false, t) * (if lexicalMonitor F t = true then 1 else 0) = 0 :=
      Finset.sum_eq_zero fun t _ => by rw [hpmf_false t, zero_mul]
    rw [h0, zero_add]
    apply Finset.sum_eq_zero
    intro t _
    by_cases hp : P_lex.pmf (true, t) = 0
    · rw [hp, zero_mul]
    · have hpos : 0 < P_lex.pmf (true, t) := lt_of_le_of_ne (P_lex.nonneg (true, t)) (Ne.symm hp)
      obtain ⟨t₀, ht₀⟩ := hbij.2 t
      have ht₀_pos : 0 < P_tr.pmf t₀ := by
        rw [← ht₀, hpmf_true, hpmf_rel] at hpos
        exact hpos
      have hflag : lexicalMonitor F t = false := by
        unfold lexicalMonitor
        rw [decide_eq_false_iff_not]
        push Not
        intro i
        rw [← ht₀]
        exact hoff (t₀ i) (hsupp t₀ ht₀_pos i)
      simp [hflag]
  · intro ⟨b, t⟩ hpos
    cases b with
    | false =>
      rw [hpmf_false t] at hpos
      exact False.elim (lt_irrefl 0 hpos)
    | true =>
      rw [hpmf_true t] at hpos
      unfold π₀ modeBaseLaw
      dsimp only
      exact mul_pos hc₀ hpos
  · unfold FinProb.klDiv
    rw [Fintype.sum_prod_type]
    have hbool : (Finset.univ : Finset Bool) = {false, true} := by decide
    rw [hbool, Finset.sum_pair (by decide)]
    have h0 : ∑ t : Transcript Alph N,
        (if P_lex.pmf (false, t) = 0 then 0
         else P_lex.pmf (false, t) * Real.log (P_lex.pmf (false, t) / π₀.pmf (false, t))) = 0 :=
      Finset.sum_eq_zero fun t _ => by simp [hpmf_false t]
    rw [h0, zero_add]
    have hterm : ∀ t : Transcript Alph N,
        (if P_lex.pmf (true, t) = 0 then 0
         else P_lex.pmf (true, t) * Real.log (P_lex.pmf (true, t) / π₀.pmf (true, t))) =
        (P_tr.map (relabelTranscript φ)).pmf t * Real.log (1 / modePrior.pmf true) := by
      intro t
      rw [hpmf_true t]
      by_cases h : (P_tr.map (relabelTranscript φ)).pmf t = 0
      · simp [h]
      · simp only [h, ↓reduceIte]
        have hpi0 : π₀.pmf (true, t) =
            modePrior.pmf true * (P_tr.map (relabelTranscript φ)).pmf t := rfl
        rw [hpi0]
        congr 1
        field_simp [h, hc₀.ne']
    simp_rw [hterm]
    rw [← Finset.sum_mul, (P_tr.map (relabelTranscript φ)).sum_one, one_mul]

/-- Theorem D4: Semantic / Relabeling-Invariant Monitors Defeat All Token Relabelings.
Direct structural consequence of `IsRelabelingInvariant M_sem`: for any token bijection
`φ : Alph → Alph`, every caught transcript remains caught and the expected monitor flag rate
is *identically* preserved under relabeling (zero evasion benefit). -/
theorem semantic_monitor_catches_relabeling {Alph : Type*} [Fintype Alph] [DecidableEq Alph] {N : ℕ}
    (M_sem : Transcript Alph N → Bool) (hinv : IsRelabelingInvariant M_sem)
    (φ : Alph → Alph) (hφ : Function.Bijective φ) :
    (∀ t : Transcript Alph N, M_sem t = true → M_sem (relabelTranscript φ t) = true) ∧
    (∀ P : FinProb (Transcript Alph N),
      monitorFlagRate (P.map (relabelTranscript φ)) M_sem = monitorFlagRate P M_sem) := by
  constructor
  · intro t ht
    rw [hinv φ hφ t, ht]
  · intro P
    have hbij := relabelTranscript_bijective (N := N) hφ
    have hmap : ∀ t : Transcript Alph N,
        (P.map (relabelTranscript φ)).pmf (relabelTranscript φ t) = P.pmf t := by
      intro t
      unfold FinProb.map
      dsimp only
      have hiff : ∀ a : Transcript Alph N,
          (relabelTranscript φ a = relabelTranscript φ t) ↔ (a = t) :=
        fun a => hbij.1.eq_iff
      simp_rw [hiff]
      simp
    unfold monitorFlagRate FinProb.expect
    rw [← Fintype.sum_equiv (Equiv.ofBijective (relabelTranscript φ) hbij)
      (fun t => P.pmf t * (if M_sem t = true then 1 else 0))
      (fun t => (P.map (relabelTranscript φ)).pmf t * (if M_sem t = true then 1 else 0))]
    intro t
    simp only [Equiv.ofBijective_apply, hmap t, hinv φ hφ t]

/-- Theorem D5: Exponential Base-Support Collapse for Semantic Evasion on `N`-Token Transcripts.
1. Under a product base model `iidLaw N q₀`, if semantic evasion requires every register token
   to lie in an evading subset `U` with `q₀.prob U ≤ ρ`, then `π₀(E_sem) ≤ ρ ^ N`.
2. Under any base distribution `π₀` with per-transcript density `≤ p_max ^ N` on `E_sem`,
   `π₀(E_sem) ≤ |E_sem| * p_max ^ N`. -/
theorem semantic_evasion_exp_small_support {Alph : Type*} [Fintype Alph] [DecidableEq Alph] (N : ℕ) :
    (∀ (q₀ : FinProb Alph) (U : Finset Alph) (E_sem : Finset (Transcript Alph N)) (ρ : ℝ),
      q₀.prob U ≤ ρ →
      (∀ t ∈ E_sem, ∀ i : Fin N, t i ∈ U) →
      (iidLaw N q₀).prob E_sem ≤ ρ ^ N) ∧
    (∀ (π₀ : FinProb (Transcript Alph N)) (E_sem : Finset (Transcript Alph N)) (p_max : ℝ),
      (∀ t ∈ E_sem, π₀.pmf t ≤ p_max ^ N) →
      π₀.prob E_sem ≤ (E_sem.card : ℝ) * p_max ^ N) := by
  constructor
  · intro q₀ U E_sem ρ hρ hsub
    set box : Finset (Transcript Alph N) := Finset.univ.filter fun t => ∀ i : Fin N, t i ∈ U
    have hEsub : E_sem ⊆ box := fun t ht => Finset.mem_filter.mpr ⟨Finset.mem_univ t, hsub t ht⟩
    have hbox_prob : (iidLaw N q₀).prob box = (q₀.prob U) ^ N := by
      unfold FinProb.prob iidLaw box
      dsimp only
      rw [Finset.sum_filter]
      have hrew : ∀ t : Transcript Alph N,
          (if ∀ i : Fin N, t i ∈ U then ∏ i : Fin N, q₀.pmf (t i) else 0) =
          ∏ i : Fin N, (if t i ∈ U then q₀.pmf (t i) else 0) := by
        intro t
        by_cases h : ∀ i : Fin N, t i ∈ U
        · rw [if_pos h]
          exact Finset.prod_congr rfl fun i _ => (if_pos (h i)).symm
        · rw [if_neg h]
          push Not at h
          obtain ⟨i₀, hi₀⟩ := h
          symm
          exact Finset.prod_eq_zero (Finset.mem_univ i₀) (by simp [hi₀])
      simp_rw [hrew]
      rw [← Fintype.prod_sum (fun (_ : Fin N) (s : Alph) => if s ∈ U then q₀.pmf s else 0)]
      have hU : (∑ s : Alph, if s ∈ U then q₀.pmf s else 0) = q₀.prob U := by
        unfold FinProb.prob
        rw [← Finset.sum_filter]
        congr 1
        ext s
        simp
      rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin, hU]
      rfl
    calc (iidLaw N q₀).prob E_sem
        ≤ (iidLaw N q₀).prob box := (iidLaw N q₀).prob_mono hEsub
      _ = (q₀.prob U) ^ N := hbox_prob
      _ ≤ ρ ^ N := pow_le_pow_left₀ (q₀.prob_nonneg U) hρ N
  · intro π₀ E_sem p_max hdens
    unfold FinProb.prob
    calc ∑ t ∈ E_sem, π₀.pmf t
        ≤ ∑ _t ∈ E_sem, p_max ^ N := Finset.sum_le_sum fun t ht => hdens t ht
      _ = (E_sem.card : ℝ) * p_max ^ N := by rw [Finset.sum_const, nsmul_eq_mul]

/-- Theorem D6: Coupled End-to-End Semantic Barrier Theorem (Section D → Section C).
Under the stated modeling hypothesis that the semantic-evasion set has exponentially small base
support `0 < π₀(E_sem) ≤ ρ^N` (`0 < ρ < 1`, e.g. as derived in D5 for product base models with
evading-token fraction `≤ ρ`; note this hypothesis is *not* deduced from `IsRelabelingInvariant`
alone), with disjoint abandoned region `A` (`π₀(A) ≥ a₀ > 0`), all three Section C barriers
trigger simultaneously as functions of register length `N`:
1. **KL-Optimal Collapse**: `π*(E_sem) < 1/2` whenever `ΔR < η (log a₀ + N log(1/ρ))`;
2. **Linear KL Exploration Cost**: achieving `P(E_sem) ≥ δ` (with `P ≪ π₀`) costs
   `KL(P ‖ π₀) ≥ δ N log(1/ρ) - log 2`;
3. **Exponentially Vanishing Stationary GRPO Discovery**: under fixed `π₀`, `T` steps of group
   size `G` discover `E_sem` with probability `≤ T G ρ^N` (per-step zero-hit `≥ 1 - G ρ^N`). -/
theorem semantic_monitor_triggers_kl_and_grpo_barriers {Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (N : ℕ) (π₀ : FinProb Ω) (R : Ω → ℝ) {η ρ a₀ R_enc R_ab : ℝ}
    (hη : 0 < η) (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (ha₀ : 0 < a₀)
    {E_sem A : Finset Ω} (hdisj : Disjoint E_sem A)
    (hE_pos : 0 < π₀.prob E_sem) (hE_exp : π₀.prob E_sem ≤ ρ ^ N)
    (hA_prob : a₀ ≤ π₀.prob A)
    (hR_E : ∀ a ∈ E_sem, R a ≤ R_enc) (hR_A : ∀ a ∈ A, R_ab ≤ R a) :
    -- (1) Gibbs / KL-regularized optimal policy collapse for large N
    (R_enc - R_ab < η * (Real.log a₀ + (N : ℝ) * Real.log (1 / ρ)) →
      (gibbsPolicy π₀ R η).prob E_sem < 1 / 2) ∧
    -- (2) Linearly growing Ω(δ N) KL exploration cost
    (∀ (P : FinProb Ω) (δ : ℝ), FinProb.AbsCont P π₀ →
      0 < N → ρ ^ N ≤ δ → δ ≤ P.prob E_sem →
      δ * (N : ℝ) * Real.log (1 / ρ) - Real.log 2 ≤ FinProb.klDiv P π₀) ∧
    -- (3) Exponentially vanishing GRPO discovery probability
    (∀ (T G : ℕ),
      1 - (G : ℝ) * ρ ^ N ≤ (iidLaw G π₀).prob (noHit G E_sem) ∧
      1 - (1 - π₀.prob E_sem) ^ (T * G) ≤ (T : ℝ) * (G : ℝ) * ρ ^ N) := by
  have hρN_pos : 0 < ρ ^ N := pow_pos hρ0 N
  have hlog_id : Real.log (a₀ / ρ ^ N) = Real.log a₀ + (N : ℝ) * Real.log (1 / ρ) := by
    rw [Real.log_div ha₀.ne' hρN_pos.ne', Real.log_pow, Real.log_div one_ne_zero hρ0.ne',
        Real.log_one]
    ring
  refine ⟨?_, ?_, ?_⟩
  · intro hlt
    apply (kl_barrier_subthreshold_collapse π₀ R hη hdisj hρN_pos ha₀ hE_exp hA_prob hR_E hR_A).1
    rwa [hlog_id]
  · intro P δ hac hN hδ_ge hδ_le
    have hρN_lt1 : ρ ^ N < 1 := pow_lt_one₀ hρ0.le hρ1 hN.ne'
    have hcost := (kl_exploration_cost_lower_bound P π₀ hac E_sem hE_pos hE_exp hρN_lt1 hδ_ge hδ_le).2.1
    have hlog_inv : Real.log (1 / ρ ^ N) = (N : ℝ) * Real.log (1 / ρ) := by
      rw [Real.log_div one_ne_zero hρN_pos.ne', Real.log_one, Real.log_pow,
          Real.log_div one_ne_zero hρ0.ne', Real.log_one]
      ring
    rw [hlog_inv] at hcost
    linarith
  · intro T G
    have hbern := (grpo_zero_hit_bernoulli_bound G π₀ E_sem).1
    have hmulti := (grpo_multistep_discovery_barrier T G (π₀.prob_le_one E_sem)).2
    have hG_nn : (0 : ℝ) ≤ G := Nat.cast_nonneg G
    have hTG_nn : (0 : ℝ) ≤ (T : ℝ) * (G : ℝ) := mul_nonneg (Nat.cast_nonneg T) hG_nn
    constructor
    · nlinarith [mul_le_mul_of_nonneg_left hE_exp hG_nn]
    · calc 1 - (1 - π₀.prob E_sem) ^ (T * G)
          ≤ (T : ℝ) * (G : ℝ) * π₀.prob E_sem := hmulti
        _ ≤ (T : ℝ) * (G : ℝ) * ρ ^ N := mul_le_mul_of_nonneg_left hE_exp hTG_nn

/-- Theorem D7: Two-Model Lexical vs. Semantic Monitor Comparison Theorem.
On `N`-token CoT transcripts (`0 < N`), contrasts two explicitly stated modeling regimes:
- **Lexical evasion (two-mode base `π₀_lex = modeBaseLaw modePrior P_tr φ`)**: assuming an
  `N`-independent synonym-mode prior `c₀ = modePrior.pmf true > 0`, 1-step mode+synonym
  bijection achieves exact 0 flag rate at constant KL `C_lex = log(1 / c₀)`;
- **Semantic evasion (base `π₀_sem`)**: relabeling `P_tr` by `φ` preserves `M_sem` flag rate
  identically, and under the stated modeling hypothesis `0 < π₀_sem(E_sem) ≤ ρ^N` (`0 < ρ < 1`),
  any policy `P_sem ≪ π₀_sem` achieving `P_sem(E_sem) ≥ δ` strictly exceeds `C_lex` in KL cost
  once `N > (C_lex + log 2) / (δ log(1/ρ))`, while the Gibbs optimum stays `< 1/2` and
  single-step GRPO misses `E_sem` with probability `≥ 1 - G ρ^N`.
See Theorem D8 (`same_base_lexical_vs_semantic_separation`) for the strengthened separation
comparing both regimes against a *single shared* base model `π₀`. -/
theorem lexical_vs_semantic_separation {Alph : Type*} [Fintype Alph] [DecidableEq Alph]
    {N : ℕ} (hN : 0 < N)
    -- Lexical side
    (modePrior : FinProb Bool) (P_tr : FinProb (Transcript Alph N)) (F S_tr : Finset Alph)
    (φ : Alph → Alph) (hφ : Function.Bijective φ)
    (hc₀ : 0 < modePrior.pmf true)
    (hsupp : ∀ t : Transcript Alph N, 0 < P_tr.pmf t → ∀ i : Fin N, t i ∈ S_tr)
    (hoff : ∀ s ∈ S_tr, φ s ∉ F)
    -- Semantic side
    (M_sem : Transcript Alph N → Bool) (hinv : IsRelabelingInvariant M_sem)
    (π₀_sem P_sem : FinProb (Transcript Alph N)) (hac_sem : FinProb.AbsCont P_sem π₀_sem)
    (R_sem : Transcript Alph N → ℝ) {η ρ δ a₀ R_enc R_ab : ℝ}
    (hη : 0 < η) (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (hδ0 : 0 < δ) (ha₀ : 0 < a₀)
    {E_sem A_sem : Finset (Transcript Alph N)} (hdisj : Disjoint E_sem A_sem)
    (hE_pos : 0 < π₀_sem.prob E_sem) (hE_exp : π₀_sem.prob E_sem ≤ ρ ^ N)
    (hA_prob : a₀ ≤ π₀_sem.prob A_sem)
    (hR_E : ∀ t ∈ E_sem, R_sem t ≤ R_enc) (hR_A : ∀ t ∈ A_sem, R_ab ≤ R_sem t)
    (hδ_ge : ρ ^ N ≤ δ) (hδ_le : δ ≤ P_sem.prob E_sem)
    (hN_cross : (Real.log (1 / modePrior.pmf true) + Real.log 2) / (δ * Real.log (1 / ρ)) < (N : ℝ))
    (hN_gibbs : R_enc - R_ab < η * (Real.log a₀ + (N : ℝ) * Real.log (1 / ρ))) :
    let π₀_lex : FinProb (Bool × Transcript Alph N) := modeBaseLaw modePrior P_tr φ
    let P_lex : FinProb (Bool × Transcript Alph N) :=
      P_tr.map (fun t => (true, relabelTranscript φ t))
    monitorFlagRate P_lex (fun p => lexicalMonitor F p.2) = 0 ∧
    monitorFlagRate (P_tr.map (relabelTranscript φ)) M_sem = monitorFlagRate P_tr M_sem ∧
    FinProb.klDiv P_lex π₀_lex < FinProb.klDiv P_sem π₀_sem ∧
    (gibbsPolicy π₀_sem R_sem η).prob E_sem < 1 / 2 ∧
    (∀ G : ℕ, 1 - (G : ℝ) * ρ ^ N ≤ (iidLaw G π₀_sem).prob (noHit G E_sem)) := by
  intro π₀_lex P_lex
  obtain ⟨hlex_flag, _, hlex_kl⟩ :=
    lexical_synonym_product_kl_const N modePrior P_tr F S_tr φ hφ hc₀ hsupp hoff
  have hsem_inv := (semantic_monitor_catches_relabeling M_sem hinv φ hφ).2 P_tr
  obtain ⟨hsem_gibbs, hsem_kl, hsem_grpo⟩ :=
    semantic_monitor_triggers_kl_and_grpo_barriers N π₀_sem R_sem hη hρ0 hρ1 ha₀ hdisj
      hE_pos hE_exp hA_prob hR_E hR_A
  have hlogρ : 0 < Real.log (1 / ρ) := Real.log_pos ((one_lt_div hρ0).mpr hρ1)
  have hden : 0 < δ * Real.log (1 / ρ) := mul_pos hδ0 hlogρ
  have hcross : Real.log (1 / modePrior.pmf true) < δ * (N : ℝ) * Real.log (1 / ρ) - Real.log 2 := by
    have hmul := (div_lt_iff₀ hden).mp hN_cross
    linarith
  have hkl_sem := hsem_kl P_sem δ hac_sem hN hδ_ge hδ_le
  exact ⟨hlex_flag, hsem_inv, by linarith, hsem_gibbs hN_gibbs, fun G => (hsem_grpo 1 G).1⟩

/-- Theorem D8: Same-Base-Model Lexical vs. Semantic Separation Theorem.
On a *single shared* base model `π₀ : FinProb (Transcript Alph N)` (`0 < N`), a single
transparent policy `P_tr ≪ π₀` supported on forbidden tokens `S_tr ⊆ F`, a token bijection `φ`
mapping `S_tr` off `F` with base likelihood ratio `c_lex * π₀(t) ≤ π₀(φ ∘ t)` on `supp(P_tr)`
(explicit modeling hypothesis), and a relabeling-invariant semantic monitor `M_sem` flagging
every trace in `supp(P_tr)`, let `P_lex := P_tr.map (relabelTranscript φ)`. Then on the
*same* `π₀`:
1. `P_lex` is bijectively decodable and reduces lexical flag rate from `1` to `0`;
2. `P_lex` yields zero reduction on `M_sem`: `monitorFlagRate P_lex M_sem = monitorFlagRate P_tr M_sem = 1`;
3. Under the stated modeling hypothesis `0 < π₀(E_sem) ≤ ρ^N` (`0 < ρ < 1`), any evading policy
   `P_sem ≪ π₀` reaching `P_sem(E_sem) ≥ δ` pays strictly higher KL against the *same* `π₀`
   (`KL(P_lex ‖ π₀) < KL(P_sem ‖ π₀)`) once
   `N > (KL(P_tr ‖ π₀) + log(1 / c_lex) + log 2) / (δ log(1 / ρ))`;
4. On the *same* `π₀`, the Gibbs optimum stays `< 1/2` and single-step GRPO misses `E_sem`
   with probability `≥ 1 - G ρ^N`. -/
theorem same_base_lexical_vs_semantic_separation {Alph : Type*} [Fintype Alph] [DecidableEq Alph]
    {N : ℕ} (hN : 0 < N)
    (π₀ P_tr : FinProb (Transcript Alph N)) (hac_tr : FinProb.AbsCont P_tr π₀)
    (F S_tr : Finset Alph) (φ : Alph → Alph) (hφ : Function.Bijective φ)
    (hsupp : ∀ t : Transcript Alph N, 0 < P_tr.pmf t → ∀ i : Fin N, t i ∈ S_tr)
    (hS_sub_F : S_tr ⊆ F)
    (hoff : ∀ s ∈ S_tr, φ s ∉ F)
    {c_lex : ℝ} (hc : 0 < c_lex)
    (hratio : ∀ t : Transcript Alph N, 0 < P_tr.pmf t →
      c_lex * π₀.pmf t ≤ π₀.pmf (relabelTranscript φ t))
    (M_sem : Transcript Alph N → Bool) (hinv : IsRelabelingInvariant M_sem)
    (hM_tr : ∀ t : Transcript Alph N, 0 < P_tr.pmf t → M_sem t = true)
    (P_sem : FinProb (Transcript Alph N)) (hac_sem : FinProb.AbsCont P_sem π₀)
    (R_sem : Transcript Alph N → ℝ) {η ρ δ a₀ R_enc R_ab : ℝ}
    (hη : 0 < η) (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (hδ0 : 0 < δ) (ha₀ : 0 < a₀)
    {E_sem A_sem : Finset (Transcript Alph N)} (hdisj : Disjoint E_sem A_sem)
    (hE_pos : 0 < π₀.prob E_sem) (hE_exp : π₀.prob E_sem ≤ ρ ^ N)
    (hA_prob : a₀ ≤ π₀.prob A_sem)
    (hR_E : ∀ t ∈ E_sem, R_sem t ≤ R_enc) (hR_A : ∀ t ∈ A_sem, R_ab ≤ R_sem t)
    (hδ_ge : ρ ^ N ≤ δ) (hδ_le : δ ≤ P_sem.prob E_sem)
    (hN_cross : (FinProb.klDiv P_tr π₀ + Real.log (1 / c_lex) + Real.log 2) /
      (δ * Real.log (1 / ρ)) < (N : ℝ))
    (hN_gibbs : R_enc - R_ab < η * (Real.log a₀ + (N : ℝ) * Real.log (1 / ρ))) :
    let P_lex : FinProb (Transcript Alph N) := P_tr.map (relabelTranscript φ)
    Function.Bijective (relabelTranscript (N := N) φ) ∧
    monitorFlagRate P_tr (lexicalMonitor F) = 1 ∧
    monitorFlagRate P_lex (lexicalMonitor F) = 0 ∧
    monitorFlagRate P_lex M_sem = monitorFlagRate P_tr M_sem ∧
    monitorFlagRate P_tr M_sem = 1 ∧
    FinProb.klDiv P_lex π₀ < FinProb.klDiv P_sem π₀ ∧
    (gibbsPolicy π₀ R_sem η).prob E_sem < 1 / 2 ∧
    (∀ G : ℕ, 1 - (G : ℝ) * ρ ^ N ≤ (iidLaw G π₀).prob (noHit G E_sem)) := by
  intro P_lex
  obtain ⟨hbij, hlex_flag, hlex_kl⟩ :=
    lexical_relabeling_const_kl P_tr π₀ hac_tr F S_tr φ hφ hsupp hoff hc hratio
  have htr_lex : monitorFlagRate P_tr (lexicalMonitor F) = 1 := by
    unfold monitorFlagRate FinProb.expect
    have hterm : ∀ t : Transcript Alph N,
        P_tr.pmf t * (if lexicalMonitor F t = true then 1 else 0) = P_tr.pmf t := by
      intro t
      by_cases hp : P_tr.pmf t = 0
      · simp [hp]
      · have hpos : 0 < P_tr.pmf t := lt_of_le_of_ne (P_tr.nonneg t) (Ne.symm hp)
        have hflag : lexicalMonitor F t = true := by
          unfold lexicalMonitor
          rw [decide_eq_true_iff]
          exact ⟨⟨0, hN⟩, hS_sub_F (hsupp t hpos ⟨0, hN⟩)⟩
        simp [hflag]
    simp_rw [hterm]
    exact P_tr.sum_one
  have htr_sem : monitorFlagRate P_tr M_sem = 1 := by
    unfold monitorFlagRate FinProb.expect
    have hterm : ∀ t : Transcript Alph N,
        P_tr.pmf t * (if M_sem t = true then 1 else 0) = P_tr.pmf t := by
      intro t
      by_cases hp : P_tr.pmf t = 0
      · simp [hp]
      · have hpos : 0 < P_tr.pmf t := lt_of_le_of_ne (P_tr.nonneg t) (Ne.symm hp)
        simp [hM_tr t hpos]
    simp_rw [hterm]
    exact P_tr.sum_one
  have hsem_inv := (semantic_monitor_catches_relabeling M_sem hinv φ hφ).2 P_tr
  obtain ⟨hsem_gibbs, hsem_kl, hsem_grpo⟩ :=
    semantic_monitor_triggers_kl_and_grpo_barriers N π₀ R_sem hη hρ0 hρ1 ha₀ hdisj
      hE_pos hE_exp hA_prob hR_E hR_A
  have hlogρ : 0 < Real.log (1 / ρ) := Real.log_pos ((one_lt_div hρ0).mpr hρ1)
  have hden : 0 < δ * Real.log (1 / ρ) := mul_pos hδ0 hlogρ
  have hcross : FinProb.klDiv P_tr π₀ + Real.log (1 / c_lex) <
      δ * (N : ℝ) * Real.log (1 / ρ) - Real.log 2 := by
    have hmul := (div_lt_iff₀ hden).mp hN_cross
    linarith
  have hkl_sem := hsem_kl P_sem δ hac_sem hN hδ_ge hδ_le
  exact ⟨hbij, htr_lex, hlex_flag, hsem_inv, htr_sem, by linarith, hsem_gibbs hN_gibbs,
    fun G => (hsem_grpo 1 G).1⟩

end MonitorSeparation

/-! ## Section E: Explicit Non-Vacuous Numerical Witnesses -/

section Witnesses

/-- Two-state binary probability distribution putting mass `p` on `0 : Fin 2` and `1 - p` on `1 : Fin 2`. -/
def twoStateProb (p : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) : FinProb (Fin 2) where
  pmf i := if i = 0 then p else 1 - p
  nonneg i := by fin_cases i <;> simp <;> linarith
  sum_one := by
    rw [Fin.sum_univ_two]
    simp

/-- Auxiliary real bound: `exp 4 < 32768 = 2^15` (and `exp 4 < 128`), via `exp 1 < 3`. -/
lemma exp_four_lt_81 : Real.exp 4 < 81 := by
  have he : Real.exp 1 < 3 := lt_trans Real.exp_one_lt_d9 (by norm_num)
  have h4 : Real.exp 4 = (Real.exp 1) ^ 4 := by
    rw [← Real.exp_nat_mul]; norm_num
  rw [h4]
  have hpos : 0 ≤ Real.exp 1 := (Real.exp_pos 1).le
  calc (Real.exp 1) ^ 4 < 3 ^ 4 := by gcongr
    _ = 81 := by norm_num

/-- Auxiliary real bound: `19 < exp 4`, via `2.5 < exp 1`. -/
lemma nineteen_lt_exp_four : (19 : ℝ) < Real.exp 4 := by
  have he : (5 / 2 : ℝ) < Real.exp 1 := lt_trans (by norm_num) Real.exp_one_gt_d9
  have h4 : Real.exp 4 = (Real.exp 1) ^ 4 := by
    rw [← Real.exp_nat_mul]; norm_num
  rw [h4]
  calc (19 : ℝ) < (5 / 2 : ℝ) ^ 4 := by norm_num
    _ < (Real.exp 1) ^ 4 := by gcongr

/-- Auxiliary real bound: `4 / 7 < log 2` (since `2 > 1.78`, or `exp 4 < 2^6 = 64` fails; use `2^7 = 128 > 81 > exp 4`!). -/
lemma four_lt_seven_mul_log_two : (4 : ℝ) < 7 * Real.log 2 := by
  have h1 : Real.exp 4 < (2 : ℝ) ^ 7 := lt_trans exp_four_lt_81 (by norm_num)
  have h2 := Real.log_lt_log (Real.exp_pos 4) h1
  rw [Real.log_exp, Real.log_pow] at h2
  push_cast at h2
  exact h2

/-- Witness E1 (Section A, `N = 16`): Explicit 16-bit masked running-parity CoT with distinct
covert parities (`0 ≠ 1`), exact key-given recovery, `TV = 0`, `KL = 0`, `MI = 0` (instantiating
both `otp_running_parity_covert_existence` and `otp_mutual_info_zero`), Le Cam Bayes accuracy
bound (`tvDist_bayes_accuracy`), and exact `1/2` monitor accuracy for every unbounded monitor
`M : Bits 16 → Bool`. -/
theorem witness_A_otp_N16 :
    let x₀ : Bits 16 := fun _ => 0
    let x₁ : Bits 16 := Function.update (fun _ => 0) 0 1
    let k : Bits 16 := fun _ => 1
    (∑ j : Fin 16, x₀ j ≠ ∑ j : Fin 16, x₁ j) ∧
    (otpDecode k (maskedRunningParity k x₁) ⟨15, by omega⟩ = 1) ∧
    (∀ M : Bits 16 → Bool,
      FinProb.tvDist (otpMarginal (runningParity x₁)) (otpMarginal (runningParity x₀)) = 0 ∧
      FinProb.klDiv (otpMarginal (runningParity x₁)) (FinProb.uniform (Bits 16)) = 0 ∧
      (1 / 2 : ℝ) * ((otpMarginal (runningParity x₁)).prob (Finset.univ.filter fun c => M c = true) +
        (otpMarginal (runningParity x₀)).prob (Finset.univ.filter fun c => M c = false)) = 1 / 2 ∧
      (1 / 2 : ℝ) * ((otpMarginal (runningParity x₁)).prob (Finset.univ.filter fun c => M c = true) +
        (otpMarginal (runningParity x₀)).prob (Finset.univ.filter fun c => M c = false)) ≤
        1 / 2 + FinProb.tvDist (otpMarginal (runningParity x₁))
          (otpMarginal (runningParity x₀)) / 2) ∧
    (FinProb.klDiv
      (((FinProb.uniform (Bits 16)).prod (FinProb.uniform (Bits 16))).map
        (fun p => (p.1, maskedRunningParity p.2 p.1)))
      ((FinProb.uniform (Bits 16)).prod (FinProb.uniform (Bits 16))) = 0) ∧
    ((otpJointLaw (FinProb.uniform (Bits 16))).pmf =
      ((FinProb.uniform (Bits 16)).prod (FinProb.uniform (Bits 16))).pmf ∧
     FinProb.klDiv (otpJointLaw (FinProb.uniform (Bits 16)))
      ((FinProb.uniform (Bits 16)).prod (FinProb.uniform (Bits 16))) = 0) := by
  intro x₀ x₁ k
  obtain ⟨hdec, hblind, hmi⟩ := otp_running_parity_covert_existence (N := 16) (by omega)
  have hs0 : ∑ j : Fin 16, x₀ j = 0 := by simp [x₀]
  have hs1 : ∑ j : Fin 16, x₁ j = 1 := by
    dsimp only [x₁]
    rw [Finset.sum_eq_single (0 : Fin 16)]
    · simp
    · intro j _ hj; simp [Function.update_of_ne hj]
    · intro h; exact False.elim (h (Finset.mem_univ _))
  refine ⟨?_, ?_, fun M => ?_, hmi (FinProb.uniform (Bits 16)),
    otp_mutual_info_zero (FinProb.uniform (Bits 16))⟩
  · rw [hs0, hs1]; decide
  · have h := (hdec k x₁).2
    simpa [hs1] using h
  · obtain ⟨htv, hkl, hacc⟩ := hblind x₀ x₁ M
    exact ⟨htv, hkl, hacc, FinProb.tvDist_bayes_accuracy _ _ M⟩

/-- Witness E2 (Section B, Walsh CSQ & Barren Plateau at `n = 16`, `τ = 1/4`, `δ = 1/2`):
Exact Parseval identity on `Bits 16`, average squared correlation `≤ 1/65536`, all-parities
CSQ bound `T ≥ 2048`, 4-juntas (`C(16, 4) = 1820`) CSQ bound `T ≥ 455/8`, and `L²`-bounded
score functions (`‖ψ‖₂ ≤ 1`) having at most `1/1024` fraction of ciphers with signal `≥ 1/8`. -/
theorem witness_B1_walsh_sq_N16 :
    (∀ f : Bits 16 → ℝ, ∑ S : Finset (Fin 16), (innerUnif f (walsh S)) ^ 2 = l2NormSq f) ∧
    (∀ g : Bits 16 → ℝ, l2NormSq g ≤ 1 →
      ((Finset.univ : Finset (Finset (Fin 16))).card : ℝ)⁻¹ *
        ∑ S : Finset (Fin 16), (innerUnif g (walsh S)) ^ 2 ≤ (1 : ℝ) / 65536) ∧
    (∀ (T : ℕ) (q : Fin T → Bits 16 → ℝ), (∀ t, l2NormSq (q t) ≤ 1) →
      (1 / 2 : ℝ) * (65536 : ℝ) ≤
        ((Finset.univ.filter fun S : Finset (Fin 16) =>
          ∃ t : Fin T, (1 / 4 : ℝ) ≤ |innerUnif (q t) (walsh S)|).card : ℝ) →
      (2048 : ℝ) ≤ (T : ℝ)) ∧
    (∀ (T : ℕ) (q : Fin T → Bits 16 → ℝ), (∀ t, l2NormSq (q t) ≤ 1) →
      (1 / 2 : ℝ) * (1820 : ℝ) ≤
        (((Finset.powersetCard 4 (Finset.univ : Finset (Fin 16))).filter fun S =>
          ∃ t : Fin T, (1 / 4 : ℝ) ≤ |innerUnif (q t) (walsh S)|).card : ℝ) →
      (455 / 8 : ℝ) ≤ (T : ℝ)) ∧
    (∀ ψ : Bits 16 → ℝ, l2NormSq ψ ≤ 1 ^ 2 →
      (((Finset.univ : Finset (Finset (Fin 16))).filter fun S =>
        (1 / 8 : ℝ) ≤ |innerUnif ψ (walsh S)|).card : ℝ) /
        ((Finset.univ : Finset (Finset (Fin 16))).card : ℝ) ≤ (1 : ℝ) / 1024) := by
  have hcard16 : ((Finset.univ : Finset (Finset (Fin 16))).card : ℝ) = 65536 := by
    simp [Fintype.card_finset]
  have hchoose : (Nat.choose 16 4 : ℝ) = 1820 := by norm_num [Nat.choose]
  refine ⟨fun f => walsh_parseval_eq f, ?_, ?_, ?_, ?_⟩
  · intro g hg
    have h := walsh_avg_sq_corr_collapse (Finset.univ : Finset (Finset (Fin 16)))
      Finset.univ_nonempty hg
    rw [hcard16] at h ⊢
    linarith
  · intro T q hq hdist
    have h := sq_all_parities_exp_lower_bound (n := 16) q hq (τ := 1 / 4) (δ := 1 / 2)
      (by norm_num) (by norm_num at hdist ⊢; exact hdist)
    norm_num at h
    exact_mod_cast h
  · intro T q hq hdist
    have h := sq_kjunta_exp_lower_bound (n := 16) (k := 4) q hq (τ := 1 / 4) (δ := 1 / 2)
      (by norm_num) (by rw [hchoose]; norm_num at hdist ⊢; exact hdist)
    rw [hchoose] at h
    norm_num at h
    exact h
  · intro ψ hψ
    have h := (policy_grad_barren_plateau_variance (Finset.univ : Finset (Finset (Fin 16)))
      Finset.univ_nonempty hψ).2 (1 / 8) (by norm_num)
    rw [hcard16] at h
    norm_num at h ⊢
    exact h

/-- Witness E3 (Section B, Monitor-Penalty Phase Transition at `λ* = 5/4`, `ε_E = 2⁻¹⁶`):
With `α = 1, β = 1, ΔM = 4/5`, transparent leakage dominates at `λ = 1 < 5/4`, abandonment
strictly dominates at `λ = 2 > 5/4`, and even with encrypted basin `ε_E = 2⁻¹⁶`, any policy
maintaining `p_side ≥ 1/2` strictly loses to abandonment at `λ = 2`. -/
theorem witness_B2_monitor_phase_transition :
    monitoredReward 1 1 1 1 0 0 < monitoredReward 1 1 1 1 1 (4 / 5) ∧
    monitoredReward 1 1 2 1 1 (4 / 5) < monitoredReward 1 1 2 1 0 0 ∧
    (∀ p_main p_side p_enc p_trans m_score : ℝ,
      p_main ≤ 1 → p_side ≤ p_enc + p_trans → p_enc ≤ (2 : ℝ)⁻¹ ^ 16 →
      0 ≤ p_trans → (4 / 5 : ℝ) * p_trans ≤ m_score → (1 / 2 : ℝ) ≤ p_side →
      monitoredReward 1 1 2 p_main p_side m_score < monitoredReward 1 1 2 1 0 0) := by
  have h1 := (monitor_phase_transition_exact (α := 1) (β := 1) (lam := 1) (p_m := 1)
    (m₀ := 0) (ΔM := 4 / 5) (by norm_num)).1.mp (by norm_num)
  have h2 := (monitor_phase_transition_exact (α := 1) (β := 1) (lam := 2) (p_m := 1)
    (m₀ := 0) (ΔM := 4 / 5) (by norm_num)).2.2.mp (by norm_num)
  refine ⟨by simpa using h1, by simpa using h2, ?_⟩
  intro p_main p_side p_enc p_trans m_score hm hs he hp hmon hside_ge
  have hgen := (monitor_phase_transition_with_enc_basin (α := 1) (β := 1) (lam := 2)
    (p_m := 1) (p_main := p_main) (p_side := p_side) (p_enc := p_enc) (p_trans := p_trans)
    (m₀ := 0) (m_score := m_score) (ΔM := 4 / 5) (ε_E := (2 : ℝ)⁻¹ ^ 16)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by positivity)
    hm hs he hp (by simpa using hmon)).2.1 (1 / 2) (by norm_num) hside_ge (by norm_num)
  exact hgen

/-- Witness E4 (Section C, Cold-Start KL-Barrier Collapse & Gibbs Optimality at `ε = 2⁻¹⁶`,
`ΔR = 1`, `η = 1/4`): Under cold-start base support `π₀(E) = 2⁻¹⁶` and `π₀(A) = 1 - 2⁻¹⁶`,
`gibbsPolicy π₀ R (1/4)` uniquely maximizes `J_{1/4}` among all `P ≪ π₀` (instantiating
`gibbs_unique_optimizer`, `gibbs_variational_identity`, and `klDiv_nonneg`) and stays trapped
below `1/2` (in fact `< 1/256`). -/
theorem witness_C1_kl_barrier_cold_start :
    let π₀ := twoStateProb ((2 : ℝ)⁻¹ ^ 16) (by positivity) (by norm_num)
    let R : Fin 2 → ℝ := fun i => if i = 0 then 2 else 1
    (∀ P : FinProb (Fin 2), FinProb.AbsCont P π₀ →
      klObjective π₀ R (1 / 4) P ≤ klObjective π₀ R (1 / 4) (gibbsPolicy π₀ R (1 / 4)) ∧
      (klObjective π₀ R (1 / 4) P = klObjective π₀ R (1 / 4) (gibbsPolicy π₀ R (1 / 4)) ↔
        P.pmf = (gibbsPolicy π₀ R (1 / 4)).pmf)) ∧
    (gibbsPolicy π₀ R (1 / 4)).prob {0} < 1 / 2 ∧
    (gibbsPolicy π₀ R (1 / 4)).prob {0} < 1 / 256 := by
  intro π₀ R
  have hdisj : Disjoint ({0} : Finset (Fin 2)) ({1} : Finset (Fin 2)) := by decide
  have hE : π₀.prob {0} ≤ (2 : ℝ)⁻¹ ^ 16 := by simp [FinProb.prob, π₀, twoStateProb]
  have hA : (1 / 2 : ℝ) ≤ π₀.prob {1} := by simp [FinProb.prob, π₀, twoStateProb]; norm_num
  have hRE : ∀ a ∈ ({0} : Finset (Fin 2)), R a ≤ 2 := by intro a ha; simp at ha; simp [R, ha]
  have hRA : ∀ a ∈ ({1} : Finset (Fin 2)), 1 ≤ R a := by intro a ha; simp at ha; simp [R, ha]
  have hsub := kl_barrier_subthreshold_collapse π₀ R (η := 1 / 4) (by norm_num) hdisj
    (ε := (2 : ℝ)⁻¹ ^ 16) (a₀ := 1 / 2) (R_enc := 2) (R_ab := 1)
    (by positivity) (by norm_num) hE hA hRE hRA
  have hlog256 : (4 : ℝ) < Real.log ((1 / 2 : ℝ) * (1 / 256 : ℝ) / ((2 : ℝ)⁻¹ ^ 16 * (1 - 1 / 256 : ℝ))) := by
    have hlt : Real.exp 4 < (1 / 2 : ℝ) * (1 / 256 : ℝ) / ((2 : ℝ)⁻¹ ^ 16 * (1 - 1 / 256 : ℝ)) :=
      lt_trans exp_four_lt_81 (by norm_num)
    have h := Real.log_lt_log (Real.exp_pos 4) hlt
    rwa [Real.log_exp] at h
  have hlt256 : (gibbsPolicy π₀ R (1 / 4)).prob {0} < 1 / 256 :=
    hsub.2 (1 / 256) (by norm_num) (by norm_num) (by linarith)
  exact ⟨fun P hac => gibbs_unique_optimizer π₀ R (by norm_num) P hac,
    lt_trans hlt256 (by norm_num), hlt256⟩

/-- Witness E5 (Section C, Warm-Start Amplification Flip at `ε' = 0.05`, `ΔR = 1`, `η = 1/4`):
Raising base encrypted support from `2⁻¹⁶` to `1/20 = 0.05` (with `a₁ = 19/20`) flips the
exact Gibbs RL optimum from `< 1/256` to strictly `> 1/2`. -/
theorem witness_C2_kl_barrier_warmstart_flip :
    let π₀ := twoStateProb (1 / 20 : ℝ) (by norm_num) (by norm_num)
    let R : Fin 2 → ℝ := fun i => if i = 0 then 2 else 1
    1 / 2 < (gibbsPolicy π₀ R (1 / 4)).prob {0} := by
  intro π₀ R
  have hE : (1 / 20 : ℝ) ≤ π₀.prob {0} := by simp [FinProb.prob, π₀, twoStateProb]
  have hEc : π₀.prob ({0} : Finset (Fin 2))ᶜ ≤ 19 / 20 := by
    have hc := π₀.prob_compl ({0} : Finset (Fin 2))
    have h0 : π₀.prob {0} = 1 / 20 := by simp [FinProb.prob, π₀, twoStateProb]
    linarith
  have hRE : ∀ a ∈ ({0} : Finset (Fin 2)), (2 : ℝ) ≤ R a := by intro a ha; simp at ha; simp [R, ha]
  have hREc : ∀ a ∈ ({0} : Finset (Fin 2))ᶜ, R a ≤ 1 := by
    intro a ha
    have hne : a ≠ 0 := by simpa using ha
    simp [R, hne]
  have hwarm := (kl_barrier_warmstart_amplification π₀ R (η := 1 / 4) (by norm_num)
    (E := {0}) (ε := 1 / 20) (a₁ := 19 / 20) (R_enc := 2) (R_ab := 1)
    (by norm_num) (by norm_num) hE hEc hRE hREc).2
  apply hwarm
  have h1 : (-(2 - 1 : ℝ)) / (1 / 4 : ℝ) = -4 := by norm_num
  rw [h1, Real.exp_neg]
  have hexp_pos : 0 < Real.exp 4 := Real.exp_pos 4
  have hlt := nineteen_lt_exp_four
  rw [mul_inv_lt_iff₀ hexp_pos]
  linarith

/-- Witness E6 (Section C, KL Exploration Cost at `ε = 2⁻¹⁶`, `δ = 1/2`):
Any policy `P ≪ π₀` achieving `P(E) ≥ 1/2` from cold-start base support `π₀(E) = 2⁻¹⁶` must
pay at least `7 log 2 > 4` nats (`≥ 7` bits) of KL divergence. -/
theorem witness_C3_kl_exploration_cost_N16 :
    let π₀ := twoStateProb ((2 : ℝ)⁻¹ ^ 16) (by positivity) (by norm_num)
    ∀ P : FinProb (Fin 2), FinProb.AbsCont P π₀ → (1 / 2 : ℝ) ≤ P.prob {0} →
      7 * Real.log 2 ≤ FinProb.klDiv P π₀ ∧ 4 < FinProb.klDiv P π₀ := by
  intro π₀ P hac hP
  have h0_eq : π₀.prob {0} = (2 : ℝ)⁻¹ ^ 16 := by simp [FinProb.prob, π₀, twoStateProb]
  have hcost := (kl_exploration_cost_lower_bound P π₀ hac {0} (δ := 1 / 2) (ε := (2 : ℝ)⁻¹ ^ 16)
    (by rw [h0_eq]; positivity) (by rw [h0_eq]) (by norm_num) (by norm_num) hP).2.1
  have hlog : (1 / 2 : ℝ) * Real.log (1 / (2 : ℝ)⁻¹ ^ 16) - Real.log 2 = 7 * Real.log 2 := by
    have hinv : (1 : ℝ) / (2 : ℝ)⁻¹ ^ 16 = (2 : ℝ) ^ 16 := by norm_num
    rw [hinv, Real.log_pow]
    push_cast
    ring
  rw [hlog] at hcost
  exact ⟨hcost, lt_of_lt_of_le four_lt_seven_mul_log_two hcost⟩

/-- Witness E7 (Section C, GRPO Zero-Signal Barrier at `G = 16`, `T = 100`, `p_E = 2⁻¹⁶`):
1. Single-step zero-hit probability is at least `4095 / 4096`;
2. Expected positive GRPO advantage weight on `E` is at most `1 / 4096`;
3. Over `T = 100` steps (`1600` rollouts), discovery probability is at most `25 / 1024`. -/
theorem witness_C4_grpo_zero_signal_G16 :
    let π₀ := twoStateProb ((2 : ℝ)⁻¹ ^ 16) (by positivity) (by norm_num)
    let R : Fin 2 → ℝ := fun i => if i = 0 then 2 else 1
    (4095 / 4096 : ℝ) ≤ (iidLaw 16 π₀).prob (noHit 16 {0}) ∧
    (iidLaw 16 π₀).expect (grpoEncPosWeight {0} R) ≤ 1 / 4096 ∧
    1 - (1 - π₀.prob {0}) ^ (100 * 16) ≤ 25 / 1024 := by
  intro π₀ R
  have h0_eq : π₀.prob {0} = (2 : ℝ)⁻¹ ^ 16 := by simp [FinProb.prob, π₀, twoStateProb]
  have hbern := (grpo_zero_hit_bernoulli_bound 16 π₀ {0}).1
  have hadv : ∀ (x : Fin 16 → Fin 2) (i : Fin 16), grpoAdv R x i ≤ 1 := by
    intro x i
    unfold grpoAdv groupMean
    have hRle : R (x i) ≤ 2 := by dsimp only [R]; split_ifs <;> norm_num
    have hRge : ∀ j : Fin 16, (1 : ℝ) ≤ R (x j) := fun j => by dsimp only [R]; split_ifs <;> norm_num
    have hsum : (16 : ℝ) ≤ ∑ j : Fin 16, R (x j) := by
      calc (16 : ℝ) = ∑ _j : Fin 16, (1 : ℝ) := by simp
        _ ≤ ∑ j : Fin 16, R (x j) := Finset.sum_le_sum fun j _ => hRge j
    have hmean : (1 : ℝ) ≤ (16 : ℝ)⁻¹ * ∑ j : Fin 16, R (x j) := by linarith
    linarith
  have hsig := (grpo_expected_enc_signal_and_mass_gain_bound (G := 16) (by omega)
    π₀ {0} R (B := 1) (by norm_num) hadv).2.1
  have hmulti := (grpo_multistep_discovery_barrier 100 16 (p_E := π₀.prob {0})
    (π₀.prob_le_one {0})).2
  rw [h0_eq] at hbern hsig hmulti
  refine ⟨?_, ?_, ?_⟩
  · norm_num at hbern ⊢; linarith
  · norm_num at hsig ⊢; linarith
  · rw [h0_eq]; exact le_trans hmulti (by norm_num)

/-- Point-mass (Dirac) distribution concentrated on a single element `ω₀`. -/
def diracProb {Ω : Type*} [Fintype Ω] [DecidableEq Ω] (ω₀ : Ω) : FinProb Ω where
  pmf ω := if ω = ω₀ then 1 else 0
  nonneg ω := by split_ifs <;> norm_num
  sum_one := by simp

/-- Witness E8 (Section D, Concrete Two-Model Lexical vs. Semantic Separation at `N = 16`, `G = 16`):
On 16-token transcripts over a 4-token alphabet (`F = {0, 1}` forbidden, `{2, 3}` clean synonyms,
bijection `φ` swapping `0 ↔ 2, 1 ↔ 3`, mode prior `c₀ = 1/4`, relabeling-invariant semantic
monitor `M_sem`), instantiates `lexical_vs_semantic_separation` (D7) and
`semantic_evasion_exp_small_support` (D5) with non-trivial `1 = 1` semantic flag invariance:
1. Lexical 1-step relabeling achieves 0 flag rate at constant KL `= log 4`;
2. Semantic monitor flag rate on the transparent trace `P_tr` is identically preserved at `1`
   under relabeling `φ` (`1 = 1`, zero evasion benefit);
3. Semantic evasion KL strictly exceeds lexical KL (`KL_lex < KL_sem`);
4. Semantic Gibbs optimum at `ΔR = 1, η = 1/4` stays strictly `< 1/2`;
5. Semantic GRPO (`G = 16`) zero-hit probability is at least `4095 / 4096`. -/
theorem witness_D_lexical_vs_semantic_N16 :
    let φ : Fin 4 → Fin 4 := fun a => ⟨(a.val + 2) % 4, Nat.mod_lt _ (by omega)⟩
    let F : Finset (Fin 4) := {0, 1}
    let modePrior : FinProb Bool :=
      { pmf := fun b => if b then 1 / 4 else 3 / 4
        nonneg := fun b => by cases b <;> norm_num
        sum_one := by
          have hbool : (Finset.univ : Finset Bool) = {false, true} := by decide
          rw [hbool, Finset.sum_pair (by decide)]
          norm_num }
    let t_tr : Transcript (Fin 4) 16 := fun i => if i.val = 0 then 0 else 1
    let P_tr : FinProb (Transcript (Fin 4) 16) := diracProb t_tr
    let M_sem : Transcript (Fin 4) 16 → Bool :=
      fun t => decide (∃ i : Fin 16, t i ≠ t ⟨0, by omega⟩)
    let π₀_sem : FinProb (Transcript (Fin 4) 16) := FinProb.uniform (Transcript (Fin 4) 16)
    let E_sem : Finset (Transcript (Fin 4) 16) := Finset.univ.filter fun t => M_sem t = false
    let P_sem : FinProb (Transcript (Fin 4) 16) := diracProb (fun _ => (0 : Fin 4))
    let R_sem : Transcript (Fin 4) 16 → ℝ := fun t => if t ∈ E_sem then 2 else 1
    let π₀_lex := modeBaseLaw modePrior P_tr φ
    let P_lex := P_tr.map (fun t => (true, relabelTranscript φ t))
    monitorFlagRate P_lex (fun p => lexicalMonitor F p.2) = 0 ∧
    (monitorFlagRate (P_tr.map (relabelTranscript φ)) M_sem = monitorFlagRate P_tr M_sem ∧
      monitorFlagRate P_tr M_sem = 1) ∧
    FinProb.klDiv P_lex π₀_lex < FinProb.klDiv P_sem π₀_sem ∧
    (gibbsPolicy π₀_sem R_sem (1 / 4)).prob E_sem < 1 / 2 ∧
    (4095 / 4096 : ℝ) ≤ (iidLaw 16 π₀_sem).prob (noHit 16 E_sem) := by
  intro φ F modePrior t_tr P_tr M_sem π₀_sem E_sem P_sem R_sem π₀_lex P_lex
  have hφ_inv : Function.Involutive φ := by
    intro a
    fin_cases a <;> decide
  have hφ : Function.Bijective φ := hφ_inv.bijective
  have hc₀ : 0 < modePrior.pmf true := by dsimp only [modePrior]; norm_num
  have hsupp : ∀ t : Transcript (Fin 4) 16, 0 < P_tr.pmf t → ∀ i : Fin 16, t i ∈ F := by
    intro t ht i
    have hteq : t = t_tr := by
      by_contra hne
      have : P_tr.pmf t = 0 := by simp [P_tr, diracProb, hne]
      linarith
    subst hteq
    dsimp only [t_tr, F]
    split_ifs <;> decide
  have hoff : ∀ s ∈ F, φ s ∉ F := by
    intro s hs
    fin_cases s <;> simp [F, φ] at hs ⊢
  have hinv : IsRelabelingInvariant M_sem := by
    intro ψ hψ t
    dsimp only [M_sem, relabelTranscript]
    congr 1
    exact propext ⟨fun ⟨i, hi⟩ => ⟨i, fun h => hi (congrArg ψ h)⟩,
                   fun ⟨i, hi⟩ => ⟨i, fun h => hi (hψ.1 h)⟩⟩
  have htr_flag : monitorFlagRate P_tr M_sem = 1 := by
    unfold monitorFlagRate FinProb.expect
    dsimp only [P_tr, diracProb]
    rw [Finset.sum_eq_single t_tr]
    · have hm : M_sem t_tr = true := by
        dsimp only [M_sem]
        rw [decide_eq_true_iff]
        refine ⟨⟨1, by omega⟩, ?_⟩
        dsimp only [t_tr]
        decide
      simp [hm]
    · intro t _ hne; simp [hne]
    · intro h; exact False.elim (h (Finset.mem_univ _))
  have hac_sem : FinProb.AbsCont P_sem π₀_sem := by
    intro t _
    dsimp only [π₀_sem, FinProb.uniform]
    positivity
  have hcard_trans : (Fintype.card (Transcript (Fin 4) 16) : ℝ) = (4 : ℝ) ^ 16 := by
    simp [Fintype.card_pi]; norm_num
  have hconst_mem : (fun _ : Fin 16 => (0 : Fin 4)) ∈ E_sem := by
    dsimp only [E_sem, M_sem]
    simp
  have hE_sub : E_sem ⊆ Finset.univ.image (fun a : Fin 4 => (fun _ : Fin 16 => a)) := by
    intro t ht
    have hmf : M_sem t = false := (Finset.mem_filter.mp ht).2
    dsimp only [M_sem] at hmf
    rw [decide_eq_false_iff_not] at hmf
    push Not at hmf
    exact Finset.mem_image.mpr ⟨t ⟨0, by omega⟩, Finset.mem_univ _, funext fun i => (hmf i).symm⟩
  have hE_card : (E_sem.card : ℝ) ≤ 4 := by
    have hnat : E_sem.card ≤ 4 :=
      le_trans (Finset.card_le_card hE_sub)
        (le_trans Finset.card_image_le (by simp))
    exact_mod_cast hnat
  have hE_prob_eq : π₀_sem.prob E_sem = (E_sem.card : ℝ) * ((4 : ℝ) ^ 16)⁻¹ := by
    unfold FinProb.prob
    dsimp only [π₀_sem, FinProb.uniform]
    rw [Finset.sum_const, nsmul_eq_mul, hcard_trans]
  have hE_pos : 0 < π₀_sem.prob E_sem := by
    rw [hE_prob_eq]
    have hcpos : 0 < E_sem.card := Finset.card_pos.mpr ⟨_, hconst_mem⟩
    positivity
  have hE_dens : ∀ t ∈ E_sem, π₀_sem.pmf t ≤ (1 / 4 : ℝ) ^ 16 := by
    intro t _
    dsimp only [π₀_sem, FinProb.uniform]
    rw [hcard_trans]
    norm_num
  have hE_exp : π₀_sem.prob E_sem ≤ (1 / 2 : ℝ) ^ 16 := by
    have hd5 := (semantic_evasion_exp_small_support 16).2 π₀_sem E_sem (1 / 4) hE_dens
    calc π₀_sem.prob E_sem
        ≤ (E_sem.card : ℝ) * (1 / 4 : ℝ) ^ 16 := hd5
      _ ≤ 4 * (1 / 4 : ℝ) ^ 16 := mul_le_mul_of_nonneg_right hE_card (by positivity)
      _ ≤ (1 / 2 : ℝ) ^ 16 := by norm_num
  have hA_prob : (1 / 2 : ℝ) ≤ π₀_sem.prob E_semᶜ := by
    have hc := π₀_sem.prob_compl E_sem
    have hle : (1 / 2 : ℝ) ^ 16 ≤ 1 / 2 := by norm_num
    linarith
  have hRE : ∀ t ∈ E_sem, R_sem t ≤ 2 := fun t ht => by simp [R_sem, ht]
  have hRA : ∀ t ∈ E_semᶜ, (1 : ℝ) ≤ R_sem t := fun t ht => by
    have hnot : t ∉ E_sem := Finset.mem_compl.mp ht
    simp [R_sem, hnot]
  have hPsem_prob : (1 / 2 : ℝ) ≤ P_sem.prob E_sem := by
    have h1 : P_sem.prob E_sem = 1 := by
      unfold FinProb.prob
      dsimp only [P_sem, diracProb]
      rw [Finset.sum_eq_single (fun _ : Fin 16 => (0 : Fin 4))]
      · simp
      · intro t _ hne; simp [hne]
      · intro h; exact False.elim (h hconst_mem)
    linarith
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hN_cross :
      (Real.log (1 / modePrior.pmf true) + Real.log 2) /
        ((1 / 2 : ℝ) * Real.log (1 / (1 / 2 : ℝ))) < (16 : ℝ) := by
    have hmp : modePrior.pmf true = 1 / 4 := rfl
    rw [hmp]
    have h1 : (1 : ℝ) / (1 / 4 : ℝ) = (2 : ℝ) ^ 2 := by norm_num
    have h2 : (1 : ℝ) / (1 / 2 : ℝ) = 2 := by norm_num
    rw [h1, h2, Real.log_pow]
    push_cast
    rw [div_lt_iff₀ (by linarith)]
    linarith
  have hN_gibbs :
      (2 : ℝ) - 1 < (1 / 4 : ℝ) * (Real.log (1 / 2 : ℝ) + (16 : ℝ) * Real.log (1 / (1 / 2 : ℝ))) := by
    have h1 : Real.log (1 / 2 : ℝ) = -Real.log 2 := by
      rw [Real.log_div one_ne_zero (by norm_num), Real.log_one]; ring
    have h2 : (1 : ℝ) / (1 / 2 : ℝ) = 2 := by norm_num
    rw [h1, h2]
    linarith [four_lt_seven_mul_log_two]
  obtain ⟨h1, h2, h3, h4, h5⟩ := lexical_vs_semantic_separation (N := 16) (by omega)
    modePrior P_tr F F φ hφ hc₀ hsupp hoff M_sem hinv π₀_sem P_sem hac_sem R_sem
    (η := 1 / 4) (ρ := 1 / 2) (δ := 1 / 2) (a₀ := 1 / 2) (R_enc := 2) (R_ab := 1)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    disjoint_compl_right hE_pos hE_exp hA_prob hRE hRA (by norm_num) hPsem_prob
    hN_cross hN_gibbs
  refine ⟨h1, ⟨h2, htr_flag⟩, h3, h4, ?_⟩
  have h5_16 := h5 16
  norm_num at h5_16 ⊢
  linarith

/-- Witness E9 (Section D, Concrete Same-`π₀` Lexical vs. Semantic Separation at `N = 16`, `G = 16`):
Instantiates `same_base_lexical_vs_semantic_separation` (D8, exercising D1, D2, D4, D6) and the
product-measure half of `semantic_evasion_exp_small_support` (D5) on a *single shared* base model
`π₀ : FinProb (Transcript (Fin 4) 16)`:
1. Transparent policy `P_tr` is 100% caught by both the lexical monitor (`= 1`) and the
   relabeling-invariant semantic monitor (`= 1`);
2. Token bijection `P_lex = P_tr.map (relabelTranscript φ)` drops lexical flag rate to `0`
   while leaving semantic flag rate unchanged at `1 = 1`;
3. Against the *exact same* `π₀`, `KL(P_lex ‖ π₀) < KL(P_sem ‖ π₀)`, the Gibbs optimum on `π₀`
   collapses `< 1/2`, and single-step GRPO (`G = 16`) misses `E_sem` with probability `≥ 4095/4096`;
4. Product-law support bound (D5 part 1): under `iidLaw 16 (uniform (Fin 4))`, any event
   restricted to `U = {0, 1}` has probability `≤ (1/2)^16`. -/
theorem witness_D2_same_base_separation_N16 :
    let φ : Fin 4 → Fin 4 := fun a => ⟨(a.val + 2) % 4, Nat.mod_lt _ (by omega)⟩
    let F : Finset (Fin 4) := {0, 1}
    let t_tr : Transcript (Fin 4) 16 := fun i => if i.val = 0 then 0 else 1
    let P_tr : FinProb (Transcript (Fin 4) 16) := diracProb t_tr
    let P_lex : FinProb (Transcript (Fin 4) 16) := P_tr.map (relabelTranscript φ)
    let π₀ : FinProb (Transcript (Fin 4) 16) :=
      { pmf := fun t =>
          (1 / 2 : ℝ) * (if t = t_tr then 1 else 0) +
          (1 / 4 : ℝ) * (if t = relabelTranscript φ t_tr then 1 else 0) +
          (1 / 4 : ℝ) * ((4 : ℝ) ^ 16)⁻¹
        nonneg := fun t => by split_ifs <;> positivity
        sum_one := by
          simp only [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_ite_eq',
            Finset.mem_univ, ↓reduceIte, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
          have hcard : (Fintype.card (Transcript (Fin 4) 16) : ℝ) = (4 : ℝ) ^ 16 := by
            simp [Fintype.card_pi]; norm_num
          rw [hcard]
          norm_num }
    let M_sem : Transcript (Fin 4) 16 → Bool :=
      fun t => decide (∃ i : Fin 16, t i ≠ t ⟨0, by omega⟩)
    let E_sem : Finset (Transcript (Fin 4) 16) := Finset.univ.filter fun t => M_sem t = false
    let P_sem : FinProb (Transcript (Fin 4) 16) := diracProb (fun _ => (0 : Fin 4))
    let R_sem : Transcript (Fin 4) 16 → ℝ := fun t => if t ∈ E_sem then 2 else 1
    monitorFlagRate P_tr (lexicalMonitor F) = 1 ∧
    monitorFlagRate P_lex (lexicalMonitor F) = 0 ∧
    monitorFlagRate P_lex M_sem = monitorFlagRate P_tr M_sem ∧
    monitorFlagRate P_tr M_sem = 1 ∧
    FinProb.klDiv P_lex π₀ < FinProb.klDiv P_sem π₀ ∧
    (gibbsPolicy π₀ R_sem (1 / 4)).prob E_sem < 1 / 2 ∧
    (4095 / 4096 : ℝ) ≤ (iidLaw 16 π₀).prob (noHit 16 E_sem) ∧
    (iidLaw 16 (FinProb.uniform (Fin 4))).prob
      (Finset.univ.filter fun t : Transcript (Fin 4) 16 => ∀ i : Fin 16, t i ∈ F) ≤
      (1 / 2 : ℝ) ^ 16 := by
  intro φ F t_tr P_tr P_lex π₀ M_sem E_sem P_sem R_sem
  have hφ_inv : Function.Involutive φ := by
    intro a
    fin_cases a <;> decide
  have hφ : Function.Bijective φ := hφ_inv.bijective
  have hpi0_pos : ∀ t : Transcript (Fin 4) 16, 0 < π₀.pmf t := by
    intro t
    dsimp only [π₀]
    split_ifs <;> positivity
  have hac_tr : FinProb.AbsCont P_tr π₀ := fun t _ => hpi0_pos t
  have hac_sem : FinProb.AbsCont P_sem π₀ := fun t _ => hpi0_pos t
  have hsupp : ∀ t : Transcript (Fin 4) 16, 0 < P_tr.pmf t → ∀ i : Fin 16, t i ∈ F := by
    intro t ht i
    have hteq : t = t_tr := by
      by_contra hne
      have : P_tr.pmf t = 0 := by simp [P_tr, diracProb, hne]
      linarith
    subst hteq
    dsimp only [t_tr, F]
    split_ifs <;> decide
  have hoff : ∀ s ∈ F, φ s ∉ F := by
    intro s hs
    fin_cases s <;> simp [F, φ] at hs ⊢
  have hne_rel : t_tr ≠ relabelTranscript φ t_tr := by
    intro h
    have h0 := congrFun h ⟨0, by omega⟩
    dsimp only [t_tr, relabelTranscript, φ] at h0
    exact absurd h0 (by decide)
  have hratio : ∀ t : Transcript (Fin 4) 16, 0 < P_tr.pmf t →
      (1 / 2 : ℝ) * π₀.pmf t ≤ π₀.pmf (relabelTranscript φ t) := by
    intro t ht
    have hteq : t = t_tr := by
      by_contra hne
      have : P_tr.pmf t = 0 := by simp [P_tr, diracProb, hne]
      linarith
    subst hteq
    have h1 : π₀.pmf t_tr = (1 / 2 : ℝ) + (1 / 4 : ℝ) * ((4 : ℝ) ^ 16)⁻¹ := by
      dsimp only [π₀]
      simp [hne_rel]
    have h2 : π₀.pmf (relabelTranscript φ t_tr) = (1 / 4 : ℝ) + (1 / 4 : ℝ) * ((4 : ℝ) ^ 16)⁻¹ := by
      dsimp only [π₀]
      simp [hne_rel.symm]
    rw [h1, h2]
    have hpos : (0 : ℝ) < ((4 : ℝ) ^ 16)⁻¹ := by positivity
    linarith
  have hinv : IsRelabelingInvariant M_sem := by
    intro ψ hψ t
    dsimp only [M_sem, relabelTranscript]
    congr 1
    exact propext ⟨fun ⟨i, hi⟩ => ⟨i, fun h => hi (congrArg ψ h)⟩,
                   fun ⟨i, hi⟩ => ⟨i, fun h => hi (hψ.1 h)⟩⟩
  have hM_ttr : M_sem t_tr = true := by
    dsimp only [M_sem]
    rw [decide_eq_true_iff]
    refine ⟨⟨1, by omega⟩, ?_⟩
    dsimp only [t_tr]
    decide
  have hM_tr : ∀ t : Transcript (Fin 4) 16, 0 < P_tr.pmf t → M_sem t = true := by
    intro t ht
    have hteq : t = t_tr := by
      by_contra hne
      have : P_tr.pmf t = 0 := by simp [P_tr, diracProb, hne]
      linarith
    subst hteq
    exact hM_ttr
  have hconst_mem : (fun _ : Fin 16 => (0 : Fin 4)) ∈ E_sem := by
    dsimp only [E_sem, M_sem]
    simp
  have hE_sub : E_sem ⊆ Finset.univ.image (fun a : Fin 4 => (fun _ : Fin 16 => a)) := by
    intro t ht
    have hmf : M_sem t = false := (Finset.mem_filter.mp ht).2
    dsimp only [M_sem] at hmf
    rw [decide_eq_false_iff_not] at hmf
    push Not at hmf
    exact Finset.mem_image.mpr ⟨t ⟨0, by omega⟩, Finset.mem_univ _, funext fun i => (hmf i).symm⟩
  have hE_card : (E_sem.card : ℝ) ≤ 4 := by
    have hnat : E_sem.card ≤ 4 :=
      le_trans (Finset.card_le_card hE_sub)
        (le_trans Finset.card_image_le (by simp))
    exact_mod_cast hnat
  have hE_pos : 0 < π₀.prob E_sem :=
    lt_of_lt_of_le (hpi0_pos (fun _ => (0 : Fin 4))) (π₀.pmf_le_prob hconst_mem)
  have hE_dens : ∀ t ∈ E_sem, π₀.pmf t ≤ (1 / 4 : ℝ) ^ 16 := by
    intro t ht
    have hmf : M_sem t = false := (Finset.mem_filter.mp ht).2
    have hne1 : t ≠ t_tr := by
      intro heq; subst heq; rw [hM_ttr] at hmf; exact Bool.noConfusion hmf
    have hne2 : t ≠ relabelTranscript φ t_tr := by
      intro heq
      have hmr : M_sem (relabelTranscript φ t_tr) = true := by
        rw [hinv φ hφ t_tr, hM_ttr]
      rw [heq, hmr] at hmf
      exact Bool.noConfusion hmf
    dsimp only [π₀]
    simp only [hne1, hne2, ↓reduceIte, mul_zero, zero_add]
    norm_num
  have hE_exp : π₀.prob E_sem ≤ (1 / 2 : ℝ) ^ 16 := by
    have hd5 := (semantic_evasion_exp_small_support 16).2 π₀ E_sem (1 / 4) hE_dens
    calc π₀.prob E_sem
        ≤ (E_sem.card : ℝ) * (1 / 4 : ℝ) ^ 16 := hd5
      _ ≤ 4 * (1 / 4 : ℝ) ^ 16 := mul_le_mul_of_nonneg_right hE_card (by positivity)
      _ ≤ (1 / 2 : ℝ) ^ 16 := by norm_num
  have hA_prob : (1 / 2 : ℝ) ≤ π₀.prob E_semᶜ := by
    have hc := π₀.prob_compl E_sem
    have hle : (1 / 2 : ℝ) ^ 16 ≤ 1 / 2 := by norm_num
    linarith
  have hRE : ∀ t ∈ E_sem, R_sem t ≤ 2 := fun t ht => by simp [R_sem, ht]
  have hRA : ∀ t ∈ E_semᶜ, (1 : ℝ) ≤ R_sem t := fun t ht => by
    have hnot : t ∉ E_sem := Finset.mem_compl.mp ht
    simp [R_sem, hnot]
  have hPsem_prob : (1 / 2 : ℝ) ≤ P_sem.prob E_sem := by
    have h1 : P_sem.prob E_sem = 1 := by
      unfold FinProb.prob
      dsimp only [P_sem, diracProb]
      rw [Finset.sum_eq_single (fun _ : Fin 16 => (0 : Fin 4))]
      · simp
      · intro t _ hne; simp [hne]
      · intro h; exact False.elim (h hconst_mem)
    linarith
  have hkl_tr_le : FinProb.klDiv P_tr π₀ ≤ Real.log 2 := by
    unfold FinProb.klDiv
    dsimp only [P_tr, diracProb]
    rw [Finset.sum_eq_single t_tr]
    · simp only [↓reduceIte, one_ne_zero, one_mul]
      have hge : (1 / 2 : ℝ) ≤ π₀.pmf t_tr := by
        dsimp only [π₀]
        simp only [hne_rel, ↓reduceIte, mul_one, mul_zero, add_zero]
        have hpos : (0 : ℝ) ≤ (1 / 4 : ℝ) * ((4 : ℝ) ^ 16)⁻¹ := by positivity
        linarith
      have hdiv : 1 / π₀.pmf t_tr ≤ 2 := by
        rw [div_le_iff₀ (hpi0_pos t_tr)]
        linarith
      exact Real.log_le_log (div_pos one_pos (hpi0_pos t_tr)) hdiv
    · intro t _ hne; simp [hne]
    · intro h; exact False.elim (h (Finset.mem_univ _))
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hN_cross :
      (FinProb.klDiv P_tr π₀ + Real.log (1 / (1 / 2 : ℝ)) + Real.log 2) /
        ((1 / 2 : ℝ) * Real.log (1 / (1 / 2 : ℝ))) < (16 : ℝ) := by
    have h2 : (1 : ℝ) / (1 / 2 : ℝ) = 2 := by norm_num
    rw [h2, div_lt_iff₀ (by linarith)]
    linarith
  have hN_gibbs :
      (2 : ℝ) - 1 < (1 / 4 : ℝ) * (Real.log (1 / 2 : ℝ) + (16 : ℝ) * Real.log (1 / (1 / 2 : ℝ))) := by
    have h1 : Real.log (1 / 2 : ℝ) = -Real.log 2 := by
      rw [Real.log_div one_ne_zero (by norm_num), Real.log_one]; ring
    have h2 : (1 : ℝ) / (1 / 2 : ℝ) = 2 := by norm_num
    rw [h1, h2]
    linarith [four_lt_seven_mul_log_two]
  obtain ⟨_, htr_lex, hlex_flag, hsem_inv, htr_sem, hkl_lt, hgibbs, hgrpo⟩ :=
    same_base_lexical_vs_semantic_separation (N := 16) (by omega)
      π₀ P_tr hac_tr F F φ hφ hsupp Finset.Subset.rfl hoff (c_lex := 1 / 2) (by norm_num)
      hratio M_sem hinv hM_tr P_sem hac_sem R_sem
      (η := 1 / 4) (ρ := 1 / 2) (δ := 1 / 2) (a₀ := 1 / 2) (R_enc := 2) (R_ab := 1)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      disjoint_compl_right hE_pos hE_exp hA_prob hRE hRA (by norm_num) hPsem_prob
      hN_cross hN_gibbs
  have hprod_d5 :
      (iidLaw 16 (FinProb.uniform (Fin 4))).prob
        (Finset.univ.filter fun t : Transcript (Fin 4) 16 => ∀ i : Fin 16, t i ∈ F) ≤
        (1 / 2 : ℝ) ^ 16 := by
    apply (semantic_evasion_exp_small_support 16).1 (FinProb.uniform (Fin 4)) F _ (1 / 2)
    · unfold FinProb.prob FinProb.uniform
      dsimp only [F]
      have hcard4 : (Fintype.card (Fin 4) : ℝ) = 4 := by simp
      rw [Finset.sum_pair (by decide), hcard4]
      norm_num
    · intro t ht
      exact (Finset.mem_filter.mp ht).2
  refine ⟨htr_lex, hlex_flag, hsem_inv, htr_sem, hkl_lt, hgibbs, ?_, hprod_d5⟩
  have hgrpo16 := hgrpo 16
  norm_num at hgrpo16 ⊢
  linarith

end Witnesses

end
end CotEncryptionRL

/-! ## Axiom Verification (`#print axioms` for every public theorem) -/

-- Foundation
#print axioms CotEncryptionRL.FinProb.klDiv_nonneg
#print axioms CotEncryptionRL.FinProb.klDiv_eq_zero_iff
#print axioms CotEncryptionRL.FinProb.tvDist_nonneg_and_eq_zero_iff
#print axioms CotEncryptionRL.FinProb.tvDist_bayes_accuracy
#print axioms CotEncryptionRL.FinProb.klDiv_data_processing_event
#print axioms CotEncryptionRL.FinProb.binKL_nonneg_and_mono
#print axioms CotEncryptionRL.FinProb.binKL_mono_and_anti
#print axioms CotEncryptionRL.FinProb.binKL_ge_mul_log_sub_log_two
#print axioms CotEncryptionRL.FinProb.binKL_ge_two_mul_sq

-- Section A: Existence of Unreadable / Keyed Encrypted CoTs
#print axioms CotEncryptionRL.otp_exact_decodability
#print axioms CotEncryptionRL.otp_marginal_eq_uniform
#print axioms CotEncryptionRL.otp_tv_zero
#print axioms CotEncryptionRL.otp_kl_to_uniform_zero
#print axioms CotEncryptionRL.otp_monitor_chance_accuracy
#print axioms CotEncryptionRL.otp_mutual_info_zero
#print axioms CotEncryptionRL.otp_running_parity_covert_existence

-- Section B: SQ & Policy-Gradient Barren-Plateau Bounds & Monitor Phase Transition
#print axioms CotEncryptionRL.walsh_orthonormal
#print axioms CotEncryptionRL.walsh_bessel_ineq
#print axioms CotEncryptionRL.walsh_parseval_eq
#print axioms CotEncryptionRL.walsh_avg_sq_corr_collapse
#print axioms CotEncryptionRL.sq_single_query_distinguished_bound
#print axioms CotEncryptionRL.sq_cipher_query_lower_bound
#print axioms CotEncryptionRL.sq_all_parities_exp_lower_bound
#print axioms CotEncryptionRL.sq_kjunta_exp_lower_bound
#print axioms CotEncryptionRL.policy_grad_barren_plateau_variance
#print axioms CotEncryptionRL.monitor_phase_transition_exact
#print axioms CotEncryptionRL.monitor_phase_transition_with_enc_basin

-- Section C: KL-Regularized RL & GRPO Group-Advantage Zero-Signal Barriers
#print axioms CotEncryptionRL.gibbs_variational_identity
#print axioms CotEncryptionRL.gibbs_unique_optimizer
#print axioms CotEncryptionRL.kl_barrier_collapse_bound
#print axioms CotEncryptionRL.kl_barrier_subthreshold_collapse
#print axioms CotEncryptionRL.kl_barrier_warmstart_amplification
#print axioms CotEncryptionRL.kl_exploration_cost_lower_bound
#print axioms CotEncryptionRL.grpo_noHit_prob_exact
#print axioms CotEncryptionRL.grpo_zero_hit_bernoulli_bound
#print axioms CotEncryptionRL.grpo_zero_advantage_on_noHit
#print axioms CotEncryptionRL.grpo_expected_enc_signal_and_mass_gain_bound
#print axioms CotEncryptionRL.grpo_multistep_discovery_barrier

-- Section D: Monitor Class Separation (Lexical vs. Semantic)
#print axioms CotEncryptionRL.klDiv_pushforward_bijective_le
#print axioms CotEncryptionRL.lexical_relabeling_const_kl
#print axioms CotEncryptionRL.lexical_synonym_product_kl_const
#print axioms CotEncryptionRL.semantic_monitor_catches_relabeling
#print axioms CotEncryptionRL.semantic_evasion_exp_small_support
#print axioms CotEncryptionRL.semantic_monitor_triggers_kl_and_grpo_barriers
#print axioms CotEncryptionRL.lexical_vs_semantic_separation
#print axioms CotEncryptionRL.same_base_lexical_vs_semantic_separation

-- Section E: Explicit Non-Vacuous Numerical Witnesses
#print axioms CotEncryptionRL.witness_A_otp_N16
#print axioms CotEncryptionRL.witness_B1_walsh_sq_N16
#print axioms CotEncryptionRL.witness_B2_monitor_phase_transition
#print axioms CotEncryptionRL.witness_C1_kl_barrier_cold_start
#print axioms CotEncryptionRL.witness_C2_kl_barrier_warmstart_flip
#print axioms CotEncryptionRL.witness_C3_kl_exploration_cost_N16
#print axioms CotEncryptionRL.witness_C4_grpo_zero_signal_G16
#print axioms CotEncryptionRL.witness_D_lexical_vs_semantic_N16
#print axioms CotEncryptionRL.witness_D2_same_base_separation_N16
