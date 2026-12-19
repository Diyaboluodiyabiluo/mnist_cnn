import unittest
import torch
from model import CNN
from losses import ntxent_loss, supcon_loss
from main import batches


class Checks(unittest.TestCase):
    def test_model(self):
        net = CNN()
        logits, z = net(torch.randn(4,1,28,28))
        self.assertEqual(logits.shape,(4,10))
        self.assertEqual(z.shape,(4,64))
        torch.testing.assert_close(z.norm(dim=1),torch.ones(4))
        (logits.mean()+ntxent_loss(z)).backward()
        for p in net.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_losses(self):
        z = torch.nn.functional.normalize(torch.randn(8,12),dim=1)
        for y,loss in [(torch.arange(4),ntxent_loss(z)),
                       (torch.tensor([2,2,1,3]),None)]:
            ids = y.repeat(2)
            values = []
            for i in range(8):
                exp = (z[i] @ z.T / .2).exp()
                denom = sum(exp[j] for j in range(8) if i != j)
                values.append(torch.stack([-(exp[j]/denom).log() for j in range(8)
                                           if j != i and ids[i]==ids[j]]).mean())
            ref = torch.stack(values).mean()
            torch.testing.assert_close(ref,supcon_loss(z,y))
            if loss is not None:
                torch.testing.assert_close(ref,loss)

    def test_split(self):
        ids = torch.arange(100)
        for l,u in batches('semi',ids,ids[:10],ids[10:],8):
            self.assertTrue((l<10).all() and (u>=10).all())


if __name__ == '__main__':
    unittest.main()
