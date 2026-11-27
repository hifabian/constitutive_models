from .ConstitutiveModel import *


@model
class Corotational_Maxwell(ConstitutiveModel):
    name = "Corotational Maxwell"
    Wi: float = 1.0

    def rhs(self, τ, gradU):
        return 0.5*self.upper_convected(gradU, τ) \
            + 0.5*(gradU @ τ + τ @ gradU.T) \
            + (τ - (gradU+gradU.T)) / self.Wi

    def stress_tensor(self, τ, gradU):
        return τ

    def zero_state(self, ndim):
        return np.zeros((ndim,ndim))