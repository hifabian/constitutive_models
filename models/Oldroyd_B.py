from .ConstitutiveModel import *


@model
class Oldroyd_B(ConstitutiveModel):
    name = "Oldroyd-B"
    Wi: float = 1.0
    β: float

    def rhs(self, A, gradU):
        return self.upper_convected(gradU, A) + (A - np.eye(*A.shape)) / self.Wi

    def stress_tensor(self, A, gradU):
        return (1-self.β)/self.Wi * (A - np.eye(*A.shape)) + self.β * (gradU+gradU.T)

    @staticmethod
    def N1(Wi, β, ndim=3):
        return 2*(1-β)*Wi

    @staticmethod
    def uni_ext_N1(Wi, β):
        return 3*(β+(1-β)/((1-2*Wi)*(1+Wi)))


@model
class Rigid_Oldroyd_B(Oldroyd_B):
    name = "Rigid Oldroyd-B"
    Wi: float = 1.0
    β: float

    def rhs(self, A, gradU):
        return super().rhs(A, gradU) + A @ (gradU+gradU.T) @ A

    def stress_tensor(self, A, gradU):
        # NOTE: Unsure about the A @ A term, derived from L tensor
        return (1-self.β) / self.Wi * (A@A - np.eye(*A.shape)) + self.β * (gradU+gradU.T)