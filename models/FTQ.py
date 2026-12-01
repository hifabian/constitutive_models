from .ConstitutiveModel import *


@model
class FTQ(ConstitutiveModel):
    name = "Folgar-Tucker with Quadratic Closure"
    Pe: float = 1.0

    # TODO only for infinite dumbbells: no Bretherton and only Giesekus stress

    def rhs(self, A, gradU):
        n = A.shape[0]
        return self.upper_convected(gradU, A) \
            + np.trace(A@(gradU+gradU.T))*A + 2*n*(A - np.eye(*A.shape)/n) / self.Pe

    def stress_tensor(self, A, gradU):
        n = A.shape[0]
        return 6*n/self.Pe*(A - np.eye(*A.shape)/n) + 3 * np.trace(A@(gradU))*A

    def zero_state(self, ndim):
        return np.eye(ndim)/ndim
