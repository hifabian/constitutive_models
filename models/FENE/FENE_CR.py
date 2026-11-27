from .FENE import *


@model
class FENE_CR(FENE):
    name = "FENE-CR"
    Wi: float = 1.0
    β: float
    L: float

    def F(self, trA, ndim=3):
        return (self.L**2-ndim)/(self.L**2-trA)

    def G(self, trA, ndim=3):
        return (self.L**2-ndim)/(self.L**2-trA)

    @staticmethod
    def N1(Wi, β, L, ndim=3):
        return (1-β)/(2*Wi) * (L**2-ndim) * (np.sqrt(1+ 8*Wi**2/(L**2-ndim))-1)