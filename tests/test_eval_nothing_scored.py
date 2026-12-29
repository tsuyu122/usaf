"""An evaluation that scored no token must not be reported as a perplexity.

The script that made the 30B run ended its log with "4.52 -> 1.00" for a run
whose last real evaluation was 4.24: a placeholder perplexity of 1 printed as if
it had been measured. The trainer has to return "not measured" instead.
"""
import math
from types import SimpleNamespace

import torch

from usaf.trainer.evaluation import eval_perplexity


class _Replay:
    """Just enough of Replay for the perplexity arithmetic, with no layers."""

    device = torch.device("cpu")
    detach_at = -1
    n_layers = 0

    cache = SimpleNamespace(evict_all=lambda: None)

    def prelude(self, ids):
        return ids, None, None, None

    def hidden_at_detach(self, sample, adapter, hidden, pos_ids):
        return hidden

    def head_loss(self, hidden, labels):
        return torch.tensor(math.log(3.0))


def _sample(labels):
    return {"input_ids": [1, 2, 3, 4], "labels": labels}


def test_no_sample_is_not_a_perplexity():
    assert eval_perplexity(_Replay(), [], 6) is None


def test_all_labels_masked_is_not_a_perplexity():
    assert eval_perplexity(_Replay(), [_sample([-100] * 4)], 6) is None


def test_the_first_label_is_never_a_target():
    # The causal shift drops position 0, so a label only there scores nothing.
    assert eval_perplexity(_Replay(), [_sample([7, -100, -100, -100])], 6) is None


def test_scored_tokens_give_exp_of_the_mean_loss():
    ppl = eval_perplexity(_Replay(), [_sample([1, 2, 3, 4]), _sample([-100] * 4)], 6)
    assert math.isclose(ppl, 3.0, rel_tol=1e-6)
