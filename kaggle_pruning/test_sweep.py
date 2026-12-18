"""Check the parallel delta recurrence against sequential state updates."""
import unittest
import torch
from sweep import delta


class DeltaTest(unittest.TestCase):
    def test_causal_equivalence(self):
        torch.manual_seed(9)
        for n in (1, 7, 27):
            q, k, v = torch.randn(3, 2, 3, n, 16).unbind()
            q, k = (torch.nn.functional.normalize(z, dim=-1) for z in (q, k))
            g = -torch.rand(2, 3, n)
            beta = torch.rand(2, 3, n, 1)
            state = torch.zeros(2, 3, 16, 16)
            out = []
            for i in range(n):
                state = state * g[:, :, i, None, None].exp()
                key = k[:, :, i:i+1]
                diff = beta[:, :, i:i+1] * (v[:, :, i:i+1] - key @ state)
                state = state + key.transpose(-1, -2) @ diff
                out.append(q[:, :, i:i+1] @ state / 4)
            torch.testing.assert_close(delta(q,k,v,g,beta), torch.cat(out,dim=2))


if __name__ == '__main__':
    unittest.main()
