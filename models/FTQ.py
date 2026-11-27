from .ConstitutiveModel import *


@model
class FTQ(ConstitutiveModel):
    name = "Folgar-Tucker with Quadratic Closure"
    Pe: float = 1.0

    # TODO only for infinite dumbbells: no Bretherton and only Giesekus stress

    def rhs(self, A, gradU):
        return self.upper_convected(gradU, A) \
            + np.trace(A@(gradU+gradU.T))*A + 6*(A - np.eye(*A.shape)/3) / self.Pe

    def stress_tensor(self, A, gradU):
        return 3*(A - np.eye(*A.shape)/3) + 0.5*np.trace(A@(gradU))*A

    def zero_state(self, ndim):
        return np.eye(ndim)/3
