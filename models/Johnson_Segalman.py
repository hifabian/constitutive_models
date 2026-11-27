from .ConstitutiveModel import *


@model
class Johnson_Segalman(ConstitutiveModel):
    name = "Johnson-Segalman"
    Wi: float = 1.0
    β: float
    ε_0: float

    def rhs(self, A, gradU):
        D = 0.5*(gradU+gradU.T)
        return self.upper_convected(gradU, A) \
            + self.ε_0*(D @ A + A @ D) \
            + (A - np.eye(*A.shape)) / self.Wi

    def stress_tensor(self, A, gradU):
        return (1-self.β) / ((1-self.ε_0)*self.Wi) * (A - np.eye(*A.shape)) + self.β * (gradU+gradU.T)


@model
class Rigid_Johnson_Segalman(Johnson_Segalman):
    name = "Rigid Johnson-Segalman"
    Wi: float = 1.0
    β: float
    ε_0: float

    def rhs(self, A, gradU):
        return super().rhs(A, gradU) + (1-self.ε_0)*A @ (gradU+gradU.T) @ A

    def stress_tensor(self, A, gradU):
        # NOTE: Unsure about the A @ A term, derived from L tensor
        return (1-self.β) / ((1-self.ε_0)*self.Wi) * (A@A - np.eye(*A.shape)) + self.β * (gradU+gradU.T)