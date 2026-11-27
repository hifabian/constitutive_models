from .ConstitutiveModel import *


@model
class UCM(ConstitutiveModel):
    name = "UCM"
    Wi: float = 1.0

    def rhs(self, A, gradU):
        return self.upper_convected(gradU, A) + (A - np.eye(*A.shape)) / self.Wi

    def stress_tensor(self, A, gradU):
        return 1 / self.Wi * (A - np.eye(*A.shape))

    @staticmethod
    def uni_ext_N1(Wi):
        return 3/((1-2*Wi)*(1+Wi))