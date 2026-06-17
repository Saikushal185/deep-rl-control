"""Small MLP and SGD helpers built on the from-scratch autograd."""
import numpy as np

from autograd import Tensor


class MLP:
    """2-layer tanh MLP: in -> hidden -> out (linear output)."""
    def __init__(self, n_in, n_hid, n_out, seed=0):
        rng = np.random.default_rng(seed)
        k1, k2 = np.sqrt(1.0 / n_in), np.sqrt(1.0 / n_hid)
        self.W1 = Tensor(rng.standard_normal((n_in, n_hid)) * k1)
        self.b1 = Tensor(np.zeros(n_hid))
        self.W2 = Tensor(rng.standard_normal((n_hid, n_out)) * k2)
        self.b2 = Tensor(np.zeros(n_out))

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, X):
        h = (Tensor(X).matmul(self.W1) + self.b1).tanh()
        return h.matmul(self.W2) + self.b2

    def copy_from(self, other):
        for p, q in zip(self.params(), other.params()):
            p.data = q.data.copy()


def zero_grad(params):
    for p in params:
        p.grad = np.zeros_like(p.data)


def sgd_step(params, lr, clip=5.0):
    for p in params:
        g = np.clip(p.grad, -clip, clip)
        p.data -= lr * g


def gather(logits, actions):
    """Select column `actions[i]` from row i of a (N,A) Tensor -> (N,) Tensor."""
    n, a = logits.data.shape
    mask = np.zeros((n, a))
    mask[np.arange(n), actions] = 1.0
    return (logits * Tensor(mask)).sum(axis=1)
