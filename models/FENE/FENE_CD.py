from .FENE import *


@model
class FENE_CD(FENE):
    name = "FENE-CD"
    Wi: float = 1.0
    β: float
    L: float
    κ: float

    def F(self, trA, ndim=3):
        return (self.L**2-ndim)/(self.L**2-trA)

    def G(self, trA, ndim=3):
        return (self.L**2-ndim)/(self.L**2-trA)

    def Z(self, trA, ndim=3):
        return 1-self.κ+self.κ*np.sqrt(trA/ndim)