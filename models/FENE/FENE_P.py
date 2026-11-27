from .FENE import *


@model
class FENE_P(FENE):
    name = "FENE-P"
    Wi: float = 1.0
    β: float
    L: float

    def F(self, trA, ndim=3):
        return (self.L**2-ndim)/(self.L**2-trA)

    @staticmethod
    def N1(Wi, β, L, ndim=3):
        return (1-β)*L**2/Wi*(6**(2/3)*(9*L**2*Wi**4*(1+np.sqrt(1+2/27*L**2/Wi**2)))**(1/3)
                              / ((9*L**2*Wi*(1+np.sqrt(1+2/27*L**2/Wi**2)))**(2/3)-6**(1/3)*L**2)-1)