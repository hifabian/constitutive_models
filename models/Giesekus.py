from .ConstitutiveModel import *


@model
class Giesekus(ConstitutiveModel):
    name = "Giesekus"
    Wi: float = 1.0
    β: float
    α: float

    def rhs(self, A, gradU):
        I = np.eye(*A.shape)
        return self.upper_convected(gradU, A) + ((1-self.α)*I + self.α*A) @ (A-I) / self.Wi

    def stress_tensor(self, A, gradU):
        return (1-self.β)/self.Wi * (A - np.eye(*A.shape)) + self.β * (gradU+gradU.T)


@model
class Giesekus_A(ConstitutiveModel):
    name = "Giesekus A"
    Wi: float = 1.0
    β: float
    α: float

    def rhs(self, A, gradU):
        I = np.eye(*A.shape)
        return self.lower_convected(gradU, A) + ((1-self.α)*I + self.α*A) @ (A-I) / self.Wi

    def stress_tensor(self, A, gradU):
        return (1-self.β)/self.Wi * (np.eye(*A.shape) - A) + self.β * (gradU+gradU.T)