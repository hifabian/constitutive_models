from .FENE import *


@model
class FENE_PTML(FENE):
    name = "FENE-PTML"
    Wi: float = 1.0
    β: float
    L: float
    κ: float
    ε_0: float

    def F(self, trA, ndim=3):
        return (self.L**2-ndim)/(self.L**2-trA)

    def Z(self, trA, ndim=3):
        return 1-self.κ+self.κ*np.sqrt(trA/ndim)

    def E(self, trA, ndim=3):
        return 4*self.ε_0/(ndim+trA/ndim)