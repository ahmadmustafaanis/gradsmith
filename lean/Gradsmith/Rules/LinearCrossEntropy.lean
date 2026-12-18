import Gradsmith.Spec.LinearCrossEntropy
import Gradsmith.Rules.Linear
import Gradsmith.Rules.CrossEntropy

namespace Gradsmith.Rules

open Ten Spec

variable {N D V : Type} [Fintype N] [Fintype D] [Fintype V] [DecidableEq V]

/-- **Fused linear + mean cross-entropy**, by the chain rule from
`crossEntropy_isVJP` and `linear_isVJP` (needs at least one class). -/
theorem linearCrossEntropy_isVJP [Nonempty V] (y : N → V) :
    IsVJP (linearCrossEntropy (D := D) y) (linearCrossEntropyVJP y) :=
  (crossEntropy_isVJP y).comp linear_isVJP

end Gradsmith.Rules
