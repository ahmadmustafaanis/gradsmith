import Mathlib.Tactic

/-- Definitions unfolded by `vjp_eq`: every `aten.*` op and every `Spec` rule it compares
against.  (Registered in its own file because a simp attribute cannot be used in the file
that declares it.) -/
register_simp_attr vjp_unfold
