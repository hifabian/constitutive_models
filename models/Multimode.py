from .ConstitutiveModel import *


class Multimode(ConstitutiveModel):
    """
    Multimode model helper. The models should have defined a Wi or similar
    with respect to a nominal relaxation time.
    """
    name = "Multimode"

    def __init__(self, models, w):
        """
        Args:
            models (array): Underlying constitutive model(s)
            w (array):   Weighting factors for each mode
        """
        assert(len(models) == len(w)), "Length of 'models' and 'w' must be the same"
        assert(np.all(np.array(w) >= 0)), "Weights 'w' must be non-negative"

        self.nmodes = len(models)
        self.models = models
        self.w = w / np.sum(w)

    def rhs(self, A, gradU):
        res = np.empty(A.shape)
        for idx in range(self.nmodes):
            res[idx] = self.models[idx].rhs(A[idx], gradU)
        return res

    def stress_tensor(self, A, gradU):
        τ = np.zeros(A.shape[1:])
        for idx in range(self.nmodes):
            τ += self.w[idx] * self.models[idx].stress_tensor(A[idx], gradU)
        return τ

    def constraint(self, A):
        res = 0.0
        for idx in range(self.nmodes):
            res += self.models[idx].constraint(A[idx])**2
        return res

    def zero_state(self, ndim):
        A = np.zeros([self.nmodes, ndim, ndim])
        for idx in range(self.nmodes):
            A[idx] = self.models[idx].zero_state(ndim)
        return A

    def initial_guess(self, gradU):
        # initial guess; will fail on first solve and just yield this
        # by about a factor 2**0.5 too large, but otherwise fails
        res = np.empty((self.nmodes,)+gradU.shape)
        for idx in range(self.nmodes):
            res[idx] = self.models[idx].initial_guess(gradU)
        return res