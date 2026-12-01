from ..ConstitutiveModel import *


@model
class FENE(ConstitutiveModel):
    """
    Following Boyko and Stone (2024).
    """

    def F(self, trA, ndim=3):
        return 1.0

    def G(self, trA, ndim=3):
        return 1.0

    def Z(self, trA, ndim=3):
        return 1.0

    def E(self, trA, ndim=3):
        return 0.0

    def rhs(self, A, gradU):
        D = 0.5*(gradU+gradU.T)
        return self.upper_convected(gradU, A) \
            + self.E(np.trace(A), A.shape[0]) * (D @ A + A @ D) \
            + ( self.F(np.trace(A), A.shape[0]) * A - self.G(np.trace(A), A.shape[0]) * np.eye(*A.shape) ) \
                / (self.Wi * self.Z(np.trace(A), A.shape[0]))

    def stress_tensor(self, A, gradU):
        n = A.shape(0)
        E0 = self.E(n, n)
        return (1-self.β)/((1-E0)*self.Wi) \
            * ( self.F(np.trace(A), A.shape[0]) * A - np.eye(*A.shape) ) \
            + self.β * (gradU+gradU.T)