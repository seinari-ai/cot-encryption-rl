/-
Copyright (c) 2026 Seinari. All rights reserved.
Authors: Talya Klinger
-/
import CotEncryptionRL

/-! # Axiom audit for all 55 public theorems in `CotEncryptionRL`

Run with `lake env lean --trust=0 AxiomCheck.lean` to verify that every public theorem
depends only on the standard Lean axioms `[propext, Classical.choice, Quot.sound]`
(with zero `sorry`, zero `axiom`, and zero `native_decide`).
-/

-- Foundation: Finite probability, KL, TV, binary KL
#print axioms CotEncryptionRL.FinProb.klDiv_nonneg
#print axioms CotEncryptionRL.FinProb.klDiv_eq_zero_iff
#print axioms CotEncryptionRL.FinProb.tvDist_nonneg_and_eq_zero_iff
#print axioms CotEncryptionRL.FinProb.tvDist_bayes_accuracy
#print axioms CotEncryptionRL.FinProb.klDiv_data_processing_event
#print axioms CotEncryptionRL.FinProb.binKL_nonneg_and_mono
#print axioms CotEncryptionRL.FinProb.binKL_mono_and_anti
#print axioms CotEncryptionRL.FinProb.binKL_ge_mul_log_sub_log_two
#print axioms CotEncryptionRL.FinProb.binKL_ge_two_mul_sq

-- Section A: Existence of Monitor-Blind Encrypted CoTs
#print axioms CotEncryptionRL.otp_exact_decodability
#print axioms CotEncryptionRL.otp_marginal_eq_uniform
#print axioms CotEncryptionRL.otp_tv_zero
#print axioms CotEncryptionRL.otp_kl_to_uniform_zero
#print axioms CotEncryptionRL.otp_monitor_chance_accuracy
#print axioms CotEncryptionRL.otp_mutual_info_zero
#print axioms CotEncryptionRL.otp_running_parity_covert_existence

-- Section B: Walsh-Hadamard Orthogonality, CSQ Lower Bounds & Abandonment Phase Transition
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
