import torch
from tcn import SSTCN


def test_shape():
    model = SSTCN(D=8)
    x = torch.randn(2, 8, 100)
    assert model(x).shape == (2, 46, 100)


def test_causality():
    model = SSTCN(D=8).eval()          # eval() turns dropout off, a model is on .train() by default.
    x1 = torch.randn(1, 8, 100)
    x2 = x1.clone()
    x2[:, :, 50] += 1                  # change the input at t = 50 only

    with torch.no_grad():              
        y1, y2 = model(x1), model(x2)

    assert torch.allclose(y1[:, :, :50], y2[:, :, :50])        # past unchanged?
    assert not torch.allclose(y1[:, :, 50:], y2[:, :, 50:])    # present/future changed?


if __name__ == "__main__":
    test_shape()
    test_causality()
    print("all tests passed")