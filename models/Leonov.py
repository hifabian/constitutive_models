from .ConstitutiveModel import *


@model
class Leonov(ConstitutiveModel):
    """
    This implementation follows the definition of Beris and Edwards (1990, 1994).
    It is is thermodynamically consistent and was re-derived

    The stress tensor may differ by an isotropic contribution.

    For n=2, this model reduces to the Giesekus model with α=1/2.
    """
    name = "Leonov"
    altname = ["Zurich-Rheology"]
    Wi: float = 1.0
    β: float

    def rhs(self, A, gradU):
        return self.upper_convected(gradU, A) + \
            (A - np.trace(A)/A.shape[0]*np.eye(*A.shape)) @ A / self.Wi

    def stress_tensor(self, A, gradU):
        return (1-self.β) / self.Wi * A + self.β * (gradU+gradU.T)

    def constraint(self, A):
        return np.linalg.det(A) - 1.0