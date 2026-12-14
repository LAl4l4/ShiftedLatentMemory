import numpy as np
import torch

from slm.scale_probe import address, cache, contexts, frequency, mix_gain
from slm.scale_recall import examples


def test_exact_contexts_and_eos():
    x = np.array([[1, 2, 3, 4, 99, 5], [1, 2, 3, 7, 8, 9]], dtype=np.uint32)
    (early, late, y), valid = contexts(x, 99)
    assert valid.tolist() == [[True, False], [True, True]]
    assert y.tolist() == [99, 8, 9]
    assert early[0] == early[1] and late[0] != late[1]
    assert late[1] == early[2]
    assert frequency(early, early).tolist() == [2, 2, 1]
    assert address(early, 64).tolist() == (address(early, 256) % 64).tolist()


def test_last_write_and_full_tag():
    x = np.array([[1, 2, 3, 4, 5], [1, 2, 3, 4, 6]], dtype=np.uint32)
    train, _ = contexts(x, 99)
    ev, _ = contexts(np.vstack([x, [1, 2, 3, 7, 6], [8, 2, 3, 4, 6]]), 99)
    for side in (0, 1):
        hit, correct = cache(train, ev, 1, side)
        assert hit.tolist() == [True, True, False, False]
        assert correct.tolist() == [False, True, False, False]
        gain = mix_gain(np.full(4, np.log(2)), hit, correct)
        np.testing.assert_allclose(gain, np.log([0.99, 1.01, 1., 1.]))


def test_recall_cue_timing():
    keys = torch.randn(5, 64)
    def make(scenario):
        return examples(keys, torch.arange(5), scenario, torch.Generator().manual_seed(12))
    a, b = make("early"), make("late")
    assert torch.equal(a[:, 1], b[:, 1])
    assert not a[:, :, :32].any() and not b[:, :, :32].any()
    torch.testing.assert_close(a[:, 0, 32:] - b[:, 0, 32:], keys)
