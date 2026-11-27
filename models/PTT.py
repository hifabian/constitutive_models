from .ConstitutiveModel import *


@model
class lPTT(ConstitutiveModel):
    name = "lPTT"
    Wi: float = 1.0
    β: float
    ε: float

    def rhs(self, A, gradU):
        return self.upper_convected(gradU, A) \
            + (1+self.ε*(np.trace(A)-A.shape[0]))* (A - np.eye(*A.shape)) / self.Wi

    def stress_tensor(self, A, gradU):
        return (1-self.β)/self.Wi * (A - np.eye(*A.shape)) + self.β * (gradU+gradU.T)


@model
class ePTT(ConstitutiveModel):
    name = "ePTT"
    Wi: float = 1.0
    β: float
    ε: float

    def rhs(self, A, gradU):
        return self.upper_convected(gradU, A) \
            + np.exp(self.ε*(np.trace(A)-A.shape[0]))* (A - np.eye(*A.shape)) / self.Wi

    def stress_tensor(self, A, gradU):
        return (1-self.β)/self.Wi * (A - np.eye(*A.shape)) + self.β * (gradU+gradU.T)