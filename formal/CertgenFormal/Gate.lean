import CertgenFormal.Sizing

/-
# The admissibility rule, fail-closed

`FloorLaw.single_exponent_ok` (paper Appendix C.2, Appendix C.6) decides whether a
single power law describes a measured floor profile well enough to be
inverted for a sample size. A profile is **admissible** when

* the floor decreases strictly over the grid, and
* the specification test in use returns a finite p-value of at least 0.05:
  the quadratic test on the curvature of `log f` in `log n` (the
  pre-specified primary test) or the drift test on the ratio of the
  exponents fitted to the two halves of the grid (the sensitivity
  analysis), both calibrated by one parametric bootstrap.

Admissibility means "not contradicted at the available precision". The
coefficient of determination is not part of the rule: against a floor with
no single exponent anywhere, such as `n^(−1/2) + 0.35 · n^(−1/8)`, the `R²`
of a short grid stays high, so a high `R²` is no substitute for the test
(Appendix C.2).

**Fail-closed**: a missing p-value is *not* a pass, so a failed bootstrap
cannot certify a single exponent, and an increasing or flat profile is never
admissible whatever the test says. This file formalises that discipline:
the p-value is an `Option`, a `none` (the NaN of the numerical world) can
never satisfy the rule, and the verdict composes with the sizing interface
of `Sizing.lean`, where an inadmissible profile makes the prescription
return nothing at all.
-/

namespace Certgen

namespace Gate

open LinOrdField

universe u

variable {α : Type u} [LinOrdField α]

/-- The inputs of the admissibility rule: whether the floor decreases
strictly over the grid, and the p-value of the specification test in use,
as an `Option` whose `none` is the missing (NaN) p-value of a failed
bootstrap. -/
structure GateInputs (α : Type u) [LinOrdField α] where
  /-- The measured floor decreases strictly over the grid. -/
  decreasing : Bool
  /-- The specification-test p-value, if the bootstrap produced one. -/
  specP : Option α

/-- The admissibility verdict: a decreasing profile and a finite p-value
clearing the threshold. The threshold is a parameter (the production value
is `0.05`); what is proved below is the *shape* of the rule, in particular
its behaviour on missing p-values. -/
def gateAdmits (pthr : α) (g : GateInputs α) : Prop :=
  g.decreasing = true ∧ ∃ p, g.specP = some p ∧ pthr ≤ p

/-- **A NaN is not a pass.** With no p-value at all, the rule refuses,
whatever the profile: the fail-closed property, stated as a theorem. -/
theorem gate_nan_not_pass (pthr : α) (d : Bool) :
    ¬ gateAdmits pthr { decreasing := d, specP := none } := by
  intro hadmits
  have ⟨_, ⟨p, hp, _⟩⟩ := hadmits
  cases hp

/-- **A profile that does not decrease is not admissible**, whatever the
specification test returns. -/
theorem gate_not_decreasing_not_pass (pthr : α) (q : Option α) :
    ¬ gateAdmits pthr { decreasing := false, specP := q } := by
  intro hadmits
  have ⟨hd, _⟩ := hadmits
  cases hd

/-- **The pass condition, unfolded.** The rule admits the profile exactly
when both conditions hold; in particular an admission supplies the p-value
it used, so every admission carries its evidence with it. -/
theorem gate_pass_char (pthr : α) (g : GateInputs α) :
    gateAdmits pthr g ↔ g.decreasing = true ∧ ∃ p, g.specP = some p ∧ pthr ≤ p :=
  Iff.rfl

/-- **A rejection at the threshold is not a pass.** A p-value below the
threshold refuses the profile. -/
theorem gate_reject_not_pass (pthr p : α) (d : Bool) (hp : p < pthr) :
    ¬ gateAdmits pthr { decreasing := d, specP := some p } := by
  intro hadmits
  have ⟨_, ⟨q, hq, hle⟩⟩ := hadmits
  cases hq
  exact LinOrdField.not_lt_of_le hle hp

/-- **The rule composes with the sizing interface, fail-closed.** If the
fit record's `admissible` flag is false, the sizing interface of
`Sizing.lean` returns no prescription: no default, no fallback, no silently
extrapolated value. This is the theorem `Sizing.requiredLogN_eq_none`
restated at the rule's level: the discipline is not a convention but a
proved property of the interface. -/
theorem gate_fail_closed_through_sizing {f : FloorFit α}
    (h : f.admissible = false) : f.requiredLogN = none :=
  Sizing.requiredLogN_eq_none h

end Gate
end Certgen
