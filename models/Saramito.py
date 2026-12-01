from .ConstitutiveModel import *


@model
class Saramito(ConstitutiveModel):
    name = "Saramito"
    Wi: float = 1.0
    β: float
    Bn: float  # Note, not yield due to N1 contribution! (Bingham if Wi -> 0)
    n: float = 1e2

    def _smoothmax(self, a, b):
        return (a*np.exp(self.n*a)+b*np.exp(self.n*b)) / (np.exp(self.n*a)+np.exp(self.n*b))

    def rhs(self, τ, gradU):
        n = τ.shape[0]; I = np.eye(*τ.shape)
        τd = np.linalg.norm(τ-np.trace(τ)/n*I)*0.5**0.5+1e-15
        k = self._smoothmax(0, 1.0 - self.Bn/τd)
        return self.upper_convected(gradU, τ) + ( k*τ - (1-self.β)*(gradU+gradU.T) ) / self.Wi

    def stress_tensor(self, τ, gradU):
        return τ + self.β * (gradU+gradU.T)

    def zero_state(self, ndim):
        return np.zeros((ndim,ndim))

    def initial_guess(self, gradU):
        # initial guess; will fail on first solve and just yield this
        # by about a factor 2**0.5 too large, but otherwise fails
        γ = gradU + gradU.T
        return 2*1.01*self._smoothmax(self.Bn, 1e-15)*γ/np.linalg.norm(γ)


@model
class Bingham(ConstitutiveModel):
    name = "Bingham"
    inelastic = True
    Bn: float
    n: float = 1e5  # Papanastasiou (1987)

    def rhs(self, τ, gradU):
        return τ-self.zero_state(τ.shape[0])

    def stress_tensor(self, τ, gradU):
        γ = gradU+gradU.T
        γn = np.linalg.norm(γ)*0.5**0.5+1e-15  # scaling matching Saramito model
        return (1-self.Bn*np.expm1(-self.n*γn)/γn)*γ

    def zero_state(self, ndim):
        return np.zeros((ndim,ndim))