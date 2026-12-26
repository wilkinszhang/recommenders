# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from recommenders.models.deeprec.models.sequential.pytorch.gru import GRUModel


@pytest.fixture
def vocabs(tmp_path):
    paths = {}
    for name, prefix, size in [
        ("user_vocab", "U", 3),
        ("item_vocab", "I", 9),
        ("cate_vocab", "C", 4),
    ]:
        path = tmp_path / f"{name}.pkl"
        path.write_bytes(pickle.dumps({f"{prefix}{i}": i for i in range(size)}))
        paths[name] = str(path)
    return paths


def test_gru_matches_reset_before_recurrence(vocabs):
    """Check variable-length histories against individual, unpadded NumPy runs."""
    model = GRUModel(
        **vocabs,
        max_seq_length=4,
        item_embedding_dim=2,
        cate_embedding_dim=1,
        hidden_size=5,
        layer_sizes=[],
        init_value=0.5,
        seed=42,
    ).cpu()
    batch = {
        "users": torch.tensor([1, 2, 1]),
        "items": torch.tensor([3, 4, 5]),
        "cates": torch.tensor([1, 2, 3]),
        # A zero ID can be a real OOV event. Only the mask determines length.
        "item_history": torch.tensor([[2, 0, 8, 8], [8, 8, 8, 8], [3, 1, 5, 8]]),
        "item_cate_history": torch.tensor([[3, 0, 2, 2], [2, 2, 2, 2], [1, 2, 3, 2]]),
        "mask": torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 0]]),
    }
    items = model.item_lookup.weight.detach().numpy()
    cates = model.cate_lookup.weight.detach().numpy()
    gate_weights = model.gates.weight.detach().numpy().T
    candidate_weights = model.candidate.weight.detach().numpy().T
    np.testing.assert_array_equal(model.gates.bias.detach().numpy(), 1.0)
    np.testing.assert_array_equal(model.candidate.bias.detach().numpy(), 0.0)

    features = []
    for row, length in enumerate([2, 0, 3]):
        state = np.zeros(model.hidden_size)
        for step in range(length):
            x = np.r_[
                items[batch["item_history"][row, step]],
                cates[batch["item_cate_history"][row, step]],
            ]
            gates = np.r_[x, state] @ gate_weights + 1.0
            reset, update = np.split(1 / (1 + np.exp(-gates)), 2)
            candidate = np.tanh(np.r_[x, reset * state] @ candidate_weights)
            state = update * state + (1 - update) * candidate
        features.append(
            np.r_[state, items[batch["items"][row]], cates[batch["cates"][row]]]
        )

    output = model.logit_fcn.out
    expected = (
        np.array(features) @ output.weight.detach().numpy().T
        + output.bias.detach().numpy()
    )
    logits = model(batch)
    np.testing.assert_allclose(logits.detach().numpy(), expected, atol=1e-6)
    logits.sum().backward()
    for weight in (model.gates.weight, model.candidate.weight):
        assert torch.isfinite(weight.grad).all()
        assert torch.count_nonzero(weight.grad) > 0
    # Item 8 only occurs in padding, while item 0 is part of a real history.
    assert torch.count_nonzero(model.item_lookup.weight.grad[8]) == 0
    assert torch.count_nonzero(model.item_lookup.weight.grad[0]) > 0


def test_gru_empty_histories_keep_zero_state(vocabs):
    model = GRUModel(**vocabs, max_seq_length=2, seed=42).cpu()
    batch = {
        "users": torch.tensor([1, 2]),
        "items": torch.tensor([1, 3]),
        "cates": torch.tensor([1, 2]),
        "item_history": torch.tensor([[1, 2], [3, 4]]),
        "item_cate_history": torch.tensor([[1, 2], [1, 3]]),
        "mask": torch.zeros(2, 2),
    }
    model._lookup(batch)
    features = model._seq_forward(batch)
    assert torch.count_nonzero(features[:, : model.hidden_size]) == 0
    torch.testing.assert_close(
        features[:, model.hidden_size :], model.target_item_embedding
    )
    features.sum().backward()
    for layer in (model.gates, model.candidate):
        for param in layer.parameters():
            assert torch.count_nonzero(param.grad) == 0


@pytest.mark.parametrize("hidden_size", [0, -1])
def test_gru_rejects_invalid_hidden_size(vocabs, hidden_size):
    with pytest.raises(ValueError, match="hidden_size"):
        GRUModel(**vocabs, hidden_size=hidden_size)


def test_gru_predict_uses_most_recent_interactions(vocabs, tmp_path):
    examples = tmp_path / "examples"
    examples.write_text(
        "1\tU1\tI4\tC2\t400000\tI1\tC1\t100000\n"
        "1\tU1\tI4\tC2\t400000\tI1,I2,I3\tC1,C2,C3\t100000,200000,300000\n"
        "1\tU1\tI4\tC2\t400000\tI2,I3\tC2,C3\t200000,300000\n"
    )
    model = GRUModel(**vocabs, min_seq_length=2, max_seq_length=2, seed=42)
    output = tmp_path / "scores"
    model.predict(str(examples), str(output))
    # The first row is too short. The other two have identical recent histories.
    scores = np.loadtxt(output)
    assert scores.shape == (2,)
    assert scores[0] == pytest.approx(scores[1])


def test_gru_fit_eval_and_restore(vocabs, tmp_path):
    """Exercise negative sampling, checkpoint reload and ranking across batches."""
    train = tmp_path / "train"
    valid = tmp_path / "valid"
    train.write_text(
        "".join(
            f"1\tU1\tI{i}\tC1\t400000\tI1,I2\tC1,C2\t100000,200000\n"
            for i in range(3, 9)
        )
    )
    valid.write_text(
        "1\tU1\tI3\tC1\t400000\tI1,I2\tC1,C2\t100000,200000\n"
        "0\tU1\tI4\tC2\t400000\tI1,I2\tC1,C2\t100000,200000\n"
        "1\tU2\tI5\tC3\t400000\tI3\tC1\t200000\n"
        "0\tU2\tI6\tC1\t400000\tI3\tC1\t200000\n"
    )
    model = GRUModel(**vocabs, seed=42)
    initial = model.candidate.weight.detach().clone()
    model.fit(
        str(train),
        str(valid),
        epochs=1,
        batch_size=6,
        train_num_ngs=2,
        valid_num_ngs=1,
        save_model=True,
        model_dir=str(tmp_path),
    )
    assert not torch.equal(initial, model.candidate.weight)
    metrics = model.run_eval(str(valid), num_ngs=1, batch_size=3)
    assert 0 <= metrics["group_auc"] <= 1
    restored = GRUModel(**vocabs, seed=0).load_model(str(tmp_path))
    model.predict(str(valid), str(tmp_path / "scores"), batch_size=3)
    restored.predict(str(valid), str(tmp_path / "restored"), batch_size=3)
    scores = np.loadtxt(tmp_path / "scores")
    assert scores.shape == (4,)
    assert np.all((0 <= scores) & (scores <= 1))
    np.testing.assert_allclose(np.loadtxt(tmp_path / "restored"), scores)
