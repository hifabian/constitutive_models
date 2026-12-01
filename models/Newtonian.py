from .ConstitutiveModel import *


@model
class Newtonian(ConstitutiveModel):
    name = "Newtonian"
    inelastic = True

    def rhs(self, A, gradU):
        return A-self.zero_state(A.shape[0])

    def stress_tensor(self, A, gradU):
        return gradU+gradU.T