"""Fit a classifier for variable-length collections of feature vectors."""
from unittest.mock import patch

import torch
from aurora_backend import backend
import aurora_torch_scan as scans


def predict(points, lengths, encoder, head):
    hidden = torch.tanh(points @ encoder)
    bags = torch.segment_reduce(hidden, 'mean', lengths=lengths)
    return bags @ head


def train(model, dataset, initial):
    points, lengths, labels = dataset
    weights = [w.clone().requires_grad_() for w in initial]
    history = []
    for _ in range(12):
        logits = model(points, lengths, *weights)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        grads = torch.autograd.grad(loss, weights)
        history.append((loss.detach(), *grads))
        with torch.no_grad():
            for w, grad in zip(weights, grads):
                w.sub_(.4 * grad)
    return history, [w.detach() for w in weights]


def sample(size, centers):
    labels = torch.arange(size) % len(centers)
    lengths = torch.randint(3, 60, (size,))
    points = centers[labels].repeat_interleave(lengths, dim=0)
    return points + torch.randn_like(points) * .7, lengths, labels


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.manual_seed(128)
    centers = torch.tensor([[1., 0., -1., 0.], [0., 1., 0., -1.], [-1., -1., 1., 1.]])
    dataset = sample(72, centers)
    points, lengths, labels = sample(36, centers)
    initial = (torch.randn(4, 9) * .2, torch.randn(9, 3) * .2)
    reference = train(predict, dataset, initial)
    model = torch.compile(predict, fullgraph=True, backend=backend)
    with patch.object(scans, 'segment_sum', wraps=scans.segment_sum) as calls:
        actual = train(model, dataset, initial)
        logits = model(points, lengths, *actual[1])
        assert calls.call_count == 13
    torch.testing.assert_close(actual, reference, atol=4e-6, rtol=5e-5)
    torch.testing.assert_close(logits, predict(points, lengths, *reference[1]))
    correct = int((logits.argmax(1) == labels).sum())
    assert correct >= 34
    print(f'Variable-length bags {correct}/{len(labels)} correct, loss {actual[0][-1][0]:.6g}')
