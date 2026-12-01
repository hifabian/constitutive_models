from .ConstitutiveModel import *


@model
class Saramito(ConstitutiveModel):
    name = "Saramito"
    Wi: float = 1.0
    β: float
    Bn: float

    def rhs(self, τ, gradU):
        n = τ.shape[0]; I = np.eye(*τ.shape)
        τd = np.linalg.norm(τ-np.trace(τ)/n*I)+1e-15
        return self.upper_convected(gradU, τ) \
               + max(0, (τd-self.Bn)/τd)*τ / self.Wi \
               - (1-self.β)*(gradU+gradU.T)

    def stress_tensor(self, τ, gradU):
        return τ / self.Wi + self.β * (gradU+gradU.T)

    def zero_state(self, ndim):
        return np.zeros((ndim,ndim))

    def initial_guess(self, gradU):
        # initial guess; will fail on first solve and just yield this
        # by about a factor 2**0.5 too large, but otherwise fails
        γ = gradU + gradU.T
        return 1.01*max(self.Bn, 1e-15)*γ/np.linalg.norm(γ)


@model
class Bingham(ConstitutiveModel):
    name = "Bingham"
    inelastic = True
    Bn: float
    n: float = 1e5  # Papanastasiou (1987)

    def rhs(self, τ, gradU):
        return np.zeros_like(τ)

    def stress_tensor(self, τ, gradU):
        γ = gradU+gradU.T
        γn = 2*np.sqrt(np.linalg.norm(γ@γ))+1e-15  # scaling matching Saramito model
        return (1-self.Bn*np.expm1(-self.n*γn)/γn)*γ

    def zero_state(self, ndim):
        return np.zeros((ndim,ndim))