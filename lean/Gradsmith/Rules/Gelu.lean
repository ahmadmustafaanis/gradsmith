import Gradsmith.Spec.Gelu
import Gradsmith.Rules.Elementwise

namespace Gradsmith.Rules

open Ten Spec

theorem hasDerivAt_erf (x : ℝ) :
    HasDerivAt erf (2 / Real.sqrt Real.pi * Real.exp (-x ^ 2)) x := by
  have hc : Continuous fun t : ℝ => Real.exp (-t ^ 2) := by fun_prop
  exact ((hc.integral_hasStrictDerivAt 0 x).hasDerivAt).const_mul _

theorem hasDerivAt_normCdf (x : ℝ) : HasDerivAt normCdf (normPdf x) x := by
  have h2 : (0 : ℝ) < Real.sqrt 2 := by positivity
  have hpi : (0 : ℝ) < Real.sqrt Real.pi := Real.sqrt_pos.2 Real.pi_pos
  have h := ((hasDerivAt_erf (x / Real.sqrt 2)).comp x
    ((hasDerivAt_id x).div_const (Real.sqrt 2))).const_add 1 |>.div_const 2
  convert h using 1
  · funext y; simp [normCdf, Function.comp]
  · have e1 : (x / Real.sqrt 2) ^ 2 = x ^ 2 / 2 := by
      rw [div_pow, Real.sq_sqrt (by norm_num)]
    have e2 : Real.sqrt (2 * Real.pi) = Real.sqrt 2 * Real.sqrt Real.pi :=
      Real.sqrt_mul (by norm_num) _
    simp only [normPdf, e1, e2, neg_div]
    field_simp

theorem hasDerivAt_gelu (x : ℝ) : HasDerivAt gelu (gelu' x) x := by
  convert (hasDerivAt_id x).mul (hasDerivAt_normCdf x) using 1
  · funext y; simp [gelu]
  · simp [gelu']

/-- **Exact (erf) GELU.** -/
theorem gelu_isVJP {ι : Type} [Fintype ι] : IsVJP (emap (ι := ι) gelu) (emapVJP gelu') :=
  emap_isVJP gelu gelu' hasDerivAt_gelu

theorem hasDerivAt_tanh (x : ℝ) : HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x := by
  have hc := (Real.cosh_pos x).ne'
  have h := (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) hc
  convert h using 1
  · funext y; exact Real.tanh_eq_sinh_div_cosh y
  · rw [Real.tanh_eq_sinh_div_cosh]
    field_simp

theorem hasDerivAt_geluTanh (x : ℝ) : HasDerivAt geluTanh (geluTanh' x) x := by
  have hu : HasDerivAt geluTanhArg (geluTanhC * (1 + 3 * 0.044715 * x ^ 2)) x := by
    have := ((hasDerivAt_id x).add (((hasDerivAt_id x).pow 3).const_mul 0.044715)).const_mul
      geluTanhC
    convert this using 1
    · funext y; simp [geluTanhArg]
    · simp only [id]; norm_num; left; ring
  have ht := ((hasDerivAt_tanh (geluTanhArg x)).comp x hu).const_add 1
  have := ((hasDerivAt_id x).const_mul (1 / 2 : ℝ)).mul ht
  convert this using 1
  · funext y; simp [geluTanh, Function.comp]
  · simp only [geluTanh', Function.comp, id]; ring

/-- **Tanh-approximate GELU** (`approximate='tanh'`). -/
theorem geluTanh_isVJP {ι : Type} [Fintype ι] :
    IsVJP (emap (ι := ι) geluTanh) (emapVJP geluTanh') :=
  emap_isVJP geluTanh geluTanh' hasDerivAt_geluTanh

end Gradsmith.Rules
