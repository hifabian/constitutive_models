from .ConstitutiveModel import *


@model
class Newtonian(ConstitutiveModel):
    name = "Newtonian"
    inelastic = True

    def rhs(self, A, gradU):
        return np.zeros_like(A)

    def stress_tensor(self, A, gradU):
        return gradU+gradU.T