import CertgenFormal.MonteCarlo
import CertgenFormal.Probability

/-
# Exactness of the permutation test from exchangeability

`MonteCarlo.lean` proves a counting statement: in any pooled list of values,
at most a fraction `t` of the positions carry a pooled p-value at most `t`.
That is a statement about a list, not yet about a test. It becomes one under
a probabilistic hypothesis on how the observed statistic sits among the
values it is compared with. This file states that hypothesis and proves the
test exact from it, which is the formal content of the validity of the
same-law test of certgen 4.0 (`certgen.permutation_test`).

The data are a vector of statistics `T ω : Nat → α` on an outcome space `Ω`
with an expectation functional (`Probability.lean`); coordinate `0` is the
observed statistic and coordinates `1, …, B` are the statistics of `B`
permutations of the pooled sample. The hypothesis is distributional
invariance, stated through expectations: for every coordinate `j < m` there
is a permutation `π j` of the indices `0, …, m - 1` with `π j 0 = j` that
leaves the law of the vector unchanged, i.e. every expectation of a function
of the vector. Under it the rejection probability of the pooled p-value is
at most `t` for every `t` in `[0, 1]` (`randomization_valid_of`).

Two families satisfy the hypothesis.

* *Exchangeable vectors.* If `(T 0, …, T B)` is exchangeable, the
  transpositions of `0` and `j` qualify (`exchangeable_upper_valid`,
  `exchangeable_lower_valid`), and the code's p-value
  `(1 + #{b ≥ 1 : T b ≥ T 0}) / (B + 1)` is valid
  (`permutation_pvalue_valid`). For the Monte-Carlo permutation test the
  vector is exchangeable when the pooled sample's law is invariant under
  permutations of its rows (two independent samples of one law) and the `B`
  permutations are drawn independently and uniformly (Hemerik and Goeman,
  2018, Theorem 2); that step concerns the sampling of permutations and is
  not formalised here.
* *Invariance under a finite group.* For the full randomization test over a
  group `G = {g_0 = e, g_1, …}` acting on the data, coordinate `k` is
  `T(g_k · D)` and `π j` is right multiplication by `g_j`, which maps `0` to
  `j` and preserves the law of the vector when the law of `D` is
  `G`-invariant.

A test that compares the observed distance with distances between
re-splits of one real pool, as the floor test of the 3.x releases did, uses
a vector whose coordinates have different laws; it satisfies neither
hypothesis, which is why that test was miscalibrated and why the counting
lemma alone could not certify it. The pooled permutation test of §4.1
(Proposition 7) satisfies the second, and `bridge/BridgePermutation.lean`
proves its exactness.
-/

namespace Certgen

namespace Exch

open LinOrdField LinOrdFieldDiv MC Expectation ExpectationOps Replicates

universe u v

/-! ## Index transpositions -/

/-- The transposition of the indices `0` and `j`. -/
def swap0 (j k : Nat) : Nat := if k = 0 then j else if k = j then 0 else k

theorem swap0_zero (j : Nat) : swap0 j 0 = j := by
  simp [swap0]

theorem swap0_swap0 (j k : Nat) : swap0 j (swap0 j k) = k := by
  unfold swap0
  by_cases hk : k = 0
  · subst hk
    by_cases hj : j = 0
    · simp [hj]
    · simp [hj]
  · by_cases hkj : k = j
    · subst hkj
      simp [hk]
    · simp [hk, hkj]

theorem swap0_lt {j m k : Nat} (hj : j < m) : swap0 j k < m ↔ k < m := by
  unfold swap0
  by_cases hk : k = 0
  · rw [if_pos hk]
    omega
  · by_cases hkj : k = j
    · rw [if_neg hk, if_pos hkj]
      omega
    · rw [if_neg hk, if_neg hkj]

theorem count_range (b m : Nat) : (List.range m).count b = if b < m then 1 else 0 := by
  induction m with
  | zero => simp
  | succ m ih =>
      rw [List.range_succ, List.count_append, ih, List.count_singleton]
      by_cases h1 : b < m
      · have h2 : b < m + 1 := by omega
        have h3 : (m == b) = false := by
          rw [beq_eq_false_iff_ne]
          omega
        rw [if_pos h1, if_pos h2, h3]
        rfl
      · by_cases h4 : b = m
        · subst h4
          rw [if_neg h1, if_pos (Nat.lt_succ_self b), beq_self_eq_true]
          rfl
        · have h5 : ¬ b < m + 1 := by omega
          have h3 : (m == b) = false := by
            rw [beq_eq_false_iff_ne]
            omega
          rw [if_neg h1, if_neg h5, h3]
          rfl

/-- The transposition of `0` and `j < m` permutes the indices below `m`. -/
theorem perm_swap0 {j m : Nat} (hj : j < m) :
    ((List.range m).map (swap0 j)).Perm (List.range m) := by
  rw [List.perm_iff_count]
  intro a
  have hfun : ((fun x => x == a) ∘ swap0 j) = (fun k => k == swap0 j a) := by
    funext k
    apply Bool.eq_iff_iff.mpr
    simp only [Function.comp, beq_iff_eq]
    constructor
    · intro h
      rw [← h, swap0_swap0]
    · intro h
      rw [h, swap0_swap0]
  have h1 : ((List.range m).map (swap0 j)).count a = (List.range m).count (swap0 j a) := by
    unfold List.count
    rw [List.countP_map, hfun]
  rw [h1, count_range, count_range]
  by_cases ha : a < m
  · rw [if_pos ((swap0_lt hj).mpr ha), if_pos ha]
  · rw [if_neg (fun h => ha ((swap0_lt hj).mp h)), if_neg ha]

/-! ## The pool of a vector of statistics -/

section Pool

variable {α : Type u}

/-- The first `m` coordinates of a vector of statistics, as a list. -/
def pool (m : Nat) (x : Nat → α) : List α := (List.range m).map x

theorem pool_length (m : Nat) (x : Nat → α) : (pool m x).length = m := by
  unfold pool
  rw [List.length_map, List.length_range]

/-- Reindexing the coordinates by a permutation of the indices permutes the
pool. -/
theorem pool_perm (m : Nat) (x : Nat → α) {π : Nat → Nat}
    (h : ((List.range m).map π).Perm (List.range m)) :
    (pool m (fun k => x (π k))).Perm (pool m x) := by
  have e : pool m (fun k => x (π k)) = ((List.range m).map π).map x := by
    unfold pool
    rw [List.map_map]
    rfl
  rw [e]
  exact h.map x

theorem pool_succ (B : Nat) (x : Nat → α) :
    pool (B + 1) x = x 0 :: (List.range B).map (fun k => x (k + 1)) := by
  unfold pool
  rw [List.range_succ_eq_map, List.map_cons, List.map_map]
  rfl

/-- Counts are invariant under permutations of the list. -/
theorem cntP_perm (p : α → Prop) {L L' : List α} (h : L.Perm L') :
    cntP p L = cntP p L' := by
  induction h with
  | nil => rfl
  | cons a _ ih => rw [cntP_cons, cntP_cons, ih]
  | swap a b l =>
      rw [cntP_cons, cntP_cons, cntP_cons, cntP_cons]
      omega
  | trans _ _ ih1 ih2 => rw [ih1, ih2]

end Pool

section Values

variable {α : Type u} [LinOrdFieldDiv α]

theorem pUpPool_perm {L L' : List α} (h : L.Perm L') (x : α) :
    pUpPool L x = pUpPool L' x := by
  unfold pUpPool cntGe
  rw [cntP_perm _ h, h.length_eq]

theorem pLoPool_perm {L L' : List α} (h : L.Perm L') (x : α) :
    pLoPool L x = pLoPool L' x := by
  unfold pLoPool cntLb
  rw [cntP_perm _ h, h.length_eq]

theorem toα_ite (c : Prop) [Decidable c] :
    (toα (if c then 1 else 0) : α) = if c then (1 : α) else 0 := by
  by_cases h : c
  · rw [if_pos h, if_pos h, toα_one]
  · rw [if_neg h, if_neg h]
    rfl

open Classical in
/-- A sum of indicators over coordinates is the count over the pool. -/
theorem sum_ind_eq_cnt (P : α → Prop) (x : Nat → α) : ∀ (L : List Nat),
    sum (L.map (fun j => if P (x j) then (1 : α) else 0)) = toα (cntP P (L.map x)) := by
  intro L
  induction L with
  | nil => rfl
  | cons j L ih =>
      rw [List.map_cons, sum_cons, ih, List.map_cons, cntP_cons, toα_add, toα_ite]

/-- The sum of a constant over a list of indices. -/
theorem sum_const (c : α) : ∀ (L : List Nat), sum (L.map (fun _ => c)) = toα L.length * c := by
  intro L
  induction L with
  | nil =>
      show (0 : α) = toα 0 * c
      rw [toα_zero, zero_mul]
  | cons j L ih =>
      rw [List.map_cons, sum_cons, ih, List.length_cons, toα_succ, distrib_right, one_mul,
        add_comm c]

end Values

/-! ## Exactness under invariance -/

section Exactness

variable {α : Type u} {Ω : Type v} [LinOrdFieldDiv α] [Expectation α Ω]

/-- Expectations pass through finite sums over a list of indices. -/
theorem E_sum (g : Ω → Nat → α) : ∀ (L : List Nat),
    E (fun ω => sum (L.map (g ω))) = sum (L.map (fun j => E (fun ω => g ω j))) := by
  intro L
  induction L with
  | nil => exact E_zero
  | cons j L ih =>
      show E (fun ω => g ω j + sum (L.map (g ω)))
        = E (fun ω => g ω j) + sum (L.map (fun j => E (fun ω => g ω j)))
      rw [add (f := fun ω => g ω j) (g := fun ω => sum (L.map (g ω))), ih]

open Classical in
/-- **Exactness of a randomization p-value.**

`pv L x` is a p-value of the value `x` within the pool `L` that does not
depend on the order of the pool and satisfies the counting bound of
`MonteCarlo.lean` for pools of length `m`. If the law of the vector of
statistics is invariant under a permutation `π j` of the indices below `m`
that maps `0` to `j`, for every `j < m`, then the probability that the
observed statistic's p-value is at most `t` is at most `t`.

The proof: invariance makes the rejection probability of the observed
coordinate equal to that of every coordinate; their average is the expected
counting fraction of the pool; the counting bound caps it by `t`. -/
theorem randomization_valid_of (pv : List α → α → α)
    (hpv : ∀ {L L' : List α}, L.Perm L' → ∀ x, pv L x = pv L' x)
    (m : Nat) (hm : 0 < m) (t : α)
    (hcount : ∀ (L : List α), L.length = m →
      toα (cntP (fun v => pv L v ≤ t) L) / toα m ≤ t)
    (T : Ω → Nat → α) (π : Nat → Nat → Nat)
    (hperm : ∀ j, j < m → ((List.range m).map (π j)).Perm (List.range m))
    (hzero : ∀ j, j < m → π j 0 = j)
    (hinv : ∀ j, j < m → ∀ F : (Nat → α) → α,
      E (fun ω => F (T ω)) = E (fun ω => F (fun k => T ω (π j k)))) :
    prob (fun ω => pv (pool m (T ω)) (T ω 0) ≤ t) ≤ t := by
  -- the indicator of rejection at coordinate j
  let q : Ω → Nat → α := fun ω j => if pv (pool m (T ω)) (T ω j) ≤ t then 1 else 0
  -- invariance: every coordinate is rejected with the observed probability
  have hA : ∀ j, j < m →
      E (fun ω => q ω j) = prob (fun ω => pv (pool m (T ω)) (T ω 0) ≤ t) := by
    intro j hj
    have h := hinv j hj (fun x => if pv (pool m x) (x 0) ≤ t then (1 : α) else 0)
    dsimp only at h
    show E (fun ω => q ω j) = E (ind (fun ω => pv (pool m (T ω)) (T ω 0) ≤ t))
    unfold ind
    rw [h]
    congr 1
    funext ω
    show (if pv (pool m (T ω)) (T ω j) ≤ t then (1 : α) else 0)
      = (if pv (pool m (fun k => T ω (π j k))) (T ω (π j 0)) ≤ t then (1 : α) else 0)
    rw [hzero j hj, hpv (pool_perm m (T ω) (hperm j hj))]
  -- the average over coordinates is the expected counting fraction
  have hB : sum ((List.range m).map (fun j => E (fun ω => q ω j)))
      = toα m * prob (fun ω => pv (pool m (T ω)) (T ω 0) ≤ t) := by
    have e : (List.range m).map (fun j => E (fun ω => q ω j))
        = (List.range m).map (fun _ => prob (fun ω => pv (pool m (T ω)) (T ω 0) ≤ t)) := by
      apply List.map_congr_left
      intro j hj
      exact hA j (List.mem_range.mp hj)
    rw [e, sum_const, List.length_range]
  have hC : E (fun ω => sum ((List.range m).map (q ω))) ≤ t * toα m := by
    have hpt : ∀ ω, sum ((List.range m).map (q ω)) ≤ t * toα m := by
      intro ω
      have hs : sum ((List.range m).map (q ω))
          = toα (cntP (fun v => pv (pool m (T ω)) v ≤ t) (pool m (T ω))) :=
        sum_ind_eq_cnt (fun v => pv (pool m (T ω)) v ≤ t) (T ω) (List.range m)
      rw [hs]
      have hc := hcount (pool m (T ω)) (pool_length m (T ω))
      exact (div_le_iff (toα_strict hm)).mp hc
    calc E (fun ω => sum ((List.range m).map (q ω)))
        ≤ E (fun _ => t * toα m) := mono hpt
      _ = t * toα m := const _
  have hD : toα m * prob (fun ω => pv (pool m (T ω)) (T ω 0) ≤ t) ≤ t * toα m := by
    rw [← hB, ← E_sum q (List.range m)]
    exact hC
  rw [mul_comm] at hD
  exact mul_le_mul_right_cancel (toα_strict hm) hD

/-- Invariance of the law of a vector of statistics under the exchange of
coordinate `0` with any coordinate below `m`: the strength of
exchangeability the argument uses. An exchangeable vector satisfies it. -/
def SwapInvariant (m : Nat) (T : Ω → Nat → α) : Prop :=
  ∀ j, j < m → ∀ F : (Nat → α) → α,
    E (fun ω => F (T ω)) = E (fun ω => F (fun k => T ω (swap0 j k)))

/-- **Exactness of the upper-tail permutation p-value.** For an exchangeable
vector of `m` statistics, the pooled upper-tail p-value of the observed one
is at most `t` with probability at most `t`. -/
theorem exchangeable_upper_valid (m : Nat) (hm : 0 < m) (T : Ω → Nat → α)
    (hex : SwapInvariant m T) (t : α) (h0 : (0 : α) ≤ t) (h1 : t ≤ (1 : α)) :
    prob (fun ω => pUpPool (pool m (T ω)) (T ω 0) ≤ t) ≤ t :=
  randomization_valid_of pUpPool (fun h x => pUpPool_perm h x) m hm t
    (fun L hL => by
      have h := mc_upper_valid L t h0 h1 (by rw [hL]; exact hm)
      rwa [hL] at h)
    T swap0 (fun _ hj => perm_swap0 hj) (fun j _ => swap0_zero j) hex

/-- **Exactness of the lower-tail permutation p-value**, the direction that
flags generated samples closer to the reference than independent samples
are. -/
theorem exchangeable_lower_valid (m : Nat) (hm : 0 < m) (T : Ω → Nat → α)
    (hex : SwapInvariant m T) (t : α) (h0 : (0 : α) ≤ t) (h1 : t ≤ (1 : α)) :
    prob (fun ω => pLoPool (pool m (T ω)) (T ω 0) ≤ t) ≤ t :=
  randomization_valid_of pLoPool (fun h x => pLoPool_perm h x) m hm t
    (fun L hL => by
      have h := mc_lower_valid L t h0 h1 (by rw [hL]; exact hm)
      rwa [hL] at h)
    T swap0 (fun _ hj => perm_swap0 hj) (fun j _ => swap0_zero j) hex

/-- **The code's permutation p-value is exact.** With the observed statistic
as coordinate `0` and the statistics of `B` permutations as coordinates
`1, …, B`, the p-value `(1 + #{b : T b ≥ T 0}) / (B + 1)` computed by
`certgen.permutation_test` is at most `t` with probability at most `t` when
the vector is exchangeable. -/
theorem permutation_pvalue_valid (B : Nat) (T : Ω → Nat → α)
    (hex : SwapInvariant (B + 1) T) (t : α) (h0 : (0 : α) ≤ t) (h1 : t ≤ (1 : α)) :
    prob (fun ω => pUpCode ((List.range B).map (fun k => T ω (k + 1))) (T ω 0) ≤ t)
      ≤ t := by
  have h := exchangeable_upper_valid (B + 1) (Nat.succ_pos B) T hex t h0 h1
  have e : (fun ω => pUpCode ((List.range B).map (fun k => T ω (k + 1))) (T ω 0) ≤ t)
      = (fun ω => pUpPool (pool (B + 1) (T ω)) (T ω 0) ≤ t) := by
    funext ω
    rw [pool_succ, ← pUp_pool_code,
      pUpPool_perm (List.perm_append_singleton (T ω 0) _) (T ω 0)]
  rw [e]
  exact h

/-- The lower-tail counterpart of `permutation_pvalue_valid`, the p-value
`p_lo` of `certgen.permutation_test`. -/
theorem permutation_pvalue_lower_valid (B : Nat) (T : Ω → Nat → α)
    (hex : SwapInvariant (B + 1) T) (t : α) (h0 : (0 : α) ≤ t) (h1 : t ≤ (1 : α)) :
    prob (fun ω => pLoCode ((List.range B).map (fun k => T ω (k + 1))) (T ω 0) ≤ t)
      ≤ t := by
  have h := exchangeable_lower_valid (B + 1) (Nat.succ_pos B) T hex t h0 h1
  have e : (fun ω => pLoCode ((List.range B).map (fun k => T ω (k + 1))) (T ω 0) ≤ t)
      = (fun ω => pLoPool (pool (B + 1) (T ω)) (T ω 0) ≤ t) := by
    funext ω
    rw [pool_succ, ← pLo_pool_code,
      pLoPool_perm (List.perm_append_singleton (T ω 0) _) (T ω 0)]
  rw [e]
  exact h

end Exactness

end Exch
end Certgen
