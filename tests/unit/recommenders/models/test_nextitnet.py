# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from recommenders.models.deeprec.io.nextitnet_dataset import NextItNetDataset
from recommenders.models.deeprec.models.sequential.pytorch.nextitnet import (
    NextItNetModel,
)


@pytest.fixture
def vocabs(tmp_path):
    paths = {}
    for name, prefix in (("user_vocab", "U"), ("item_vocab", "I"), ("cate_vocab", "C")):
        path = tmp_path / f"{name}.pkl"
        path.write_bytes(pickle.dumps({f"{prefix}{i}": i for i in range(10)}))
        paths[name] = str(path)
    return paths


@pytest.fixture
def training_file(tmp_path):
    path = tmp_path / "train"
    path.write_text(
        "".join(
            f"1\tU{i}\tI{i}\tC{i}\t400000\tI2,I3\tC2,C3\t100000,200000\n"
            for i in (1, 2, 3, 3, 3, 3)
        )
    )
    return str(path)


def test_history_alignment_and_truncation(vocabs, tmp_path):
    path = tmp_path / "examples"
    path.write_text(
        "1\tU1\tI4\tC4\t400000\tI1\tC1\t100000\n"
        "0\tU1\tI5\tC5\t400000\tunknown,I2\tC3,C2\t100000,200000\n"
        "1\tU2\tI6\tC6\t500000\tI1,I2,I3,I4\tC1,C2,C3,C4\t1,2,3,4\n"
    )
    data = NextItNetDataset(**vocabs, max_seq_length=3)
    batch = next(data.load_data_from_file(str(path), batch_size=5, min_seq_length=2))
    np.testing.assert_array_equal(batch["item_history"], [[0, 0, 2], [2, 3, 4]])
    np.testing.assert_array_equal(batch["item_cate_history"], [[0, 3, 2], [2, 3, 4]])
    np.testing.assert_array_equal(batch["mask"], [[0, 1, 1], [1, 1, 1]])
    np.testing.assert_array_equal(batch["items"], [5, 6])
    np.testing.assert_array_equal(batch["labels"], [[0], [1]])


def test_next_item_groups_and_last_step_scores(vocabs, training_file):
    model = NextItNetModel(
        **vocabs, max_seq_length=4, min_seq_length=1, dilations=[1, 2], seed=42
    ).eval()
    batch = next(
        model.iterator.load_data_from_file(training_file, batch_size=6, batch_num_ngs=2)
    )
    # A training group predicts the next position, including the row target
    # after I3. One history is shared by all three candidates at every step.
    assert batch["item_history"].shape == (6, 4)
    assert batch["items"].shape == (6, 4, 3)
    np.testing.assert_array_equal(
        batch["items"][:, :-1, 0], batch["item_history"][:, 1:]
    )
    np.testing.assert_array_equal(batch["items"][:, -1, 0], batch["users"])
    np.testing.assert_array_equal(batch["cates"], batch["items"])
    np.testing.assert_array_equal(batch["labels"][..., 0], 1)
    np.testing.assert_array_equal(batch["labels"][..., 1:], 0)
    assert np.all(batch["items"][..., 1:] != batch["items"][..., :1])
    assert np.all(np.isin(batch["items"][..., 1:], [1, 2, 3]))

    tensors = model._to_tensors(batch)
    scores = model(tensors).view(6, 4, 3)
    for index in range(3):
        candidate = dict(tensors)
        for key in ("items", "cates"):
            candidate[key] = tensors[key][:, -1, index]
        torch.testing.assert_close(scores[:, -1, index], model(candidate).squeeze(-1))


def test_skip_batches_without_usable_negatives(vocabs, tmp_path):
    data = NextItNetDataset(**vocabs, max_seq_length=3)
    path = tmp_path / "train"
    path.write_text("1\tU1\tI2\tC1\t400000\tI1\tC1\t100000\n" * 7)
    batches = data.load_data_from_file(str(path), batch_size=5, batch_num_ngs=1)
    assert list(batches) == [None, None]


def test_dilated_block_matches_causal_convolution(vocabs):
    """Use explicit, past-only filter taps as a reference for the whole block."""
    model = (
        NextItNetModel(
            **vocabs,
            item_embedding_dim=6,
            cate_embedding_dim=2,
            kernel_size=3,
            dilations=[2],
            seed=42,
        )
        .cpu()
        .double()
    )
    block = model.blocks[0]
    x = torch.randn(2, 7, 8, dtype=torch.float64)
    values = x.numpy()

    def norm_relu(x):
        return np.maximum(
            (x - x.mean(axis=-1, keepdims=True))
            / np.sqrt(x.var(axis=-1, keepdims=True) + 1e-8),
            0,
        )

    def linear(x, layer):
        return x @ layer.weight.detach().numpy().T + layer.bias.detach().numpy()

    reduced = norm_relu(linear(norm_relu(values), block.reduce))
    kernel = block.conv.weight.detach().numpy()
    convolved = np.zeros_like(reduced)
    for step in range(7):
        for tap, offset in enumerate((4, 2, 0)):
            if step >= offset:
                convolved[:, step] += reduced[:, step - offset] @ kernel[:, :, tap].T
    expected = values + linear(norm_relu(convolved), block.expand)
    np.testing.assert_allclose(block(x).detach().numpy(), expected, atol=1e-10)
    x[:, 4:] += 1.0 * torch.randn_like(x[:, 4:])
    np.testing.assert_allclose(
        block(x).detach().numpy()[:, :4], expected[:, :4], atol=1e-10
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kernel_size": 0},
        {"dilations": []},
        {"dilations": [1, -1]},
        {"max_seq_length": 0},
    ],
)
def test_reject_invalid_convolution_settings(vocabs, kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        NextItNetModel(**vocabs, **kwargs)


def test_nextitnet_fit_eval_and_restore(vocabs, training_file, tmp_path):
    valid = tmp_path / "valid"
    valid.write_text(
        "1\tU1\tI3\tC3\t400000\tI1,I2\tC1,C2\t100000,200000\n"
        "0\tU1\tI4\tC4\t400000\tI1,I2\tC1,C2\t100000,200000\n"
        "1\tU2\tI5\tC5\t400000\tI3\tC3\t200000\n"
        "0\tU2\tI6\tC6\t400000\tI3\tC3\t200000\n"
    )
    kwargs = dict(**vocabs, max_seq_length=4, min_seq_length=1, dilations=[1, 2])
    model = NextItNetModel(**kwargs, seed=42)
    initial = model.blocks[0].conv.weight.detach().clone()
    model.fit(
        training_file,
        str(valid),
        epochs=1,
        batch_size=6,
        train_num_ngs=2,
        valid_num_ngs=1,
        embed_l2=0.0001,
        layer_l2=0.0001,
        save_model=True,
        model_dir=str(tmp_path),
    )
    assert torch.isfinite(model.blocks[0].conv.weight.grad).all()
    assert not torch.equal(initial, model.blocks[0].conv.weight)
    result = model.run_eval(str(valid), num_ngs=1, batch_size=3)
    assert 0 <= result["group_auc"] <= 1
    restored = NextItNetModel(**kwargs, seed=0).load_model(str(tmp_path))
    model.predict(str(valid), str(tmp_path / "scores"), batch_size=3)
    restored.predict(str(valid), str(tmp_path / "restored"), batch_size=3)
    scores = np.loadtxt(tmp_path / "scores")
    assert scores.shape == (4,)
    assert np.all((scores >= 0) & (scores <= 1))
    np.testing.assert_allclose(np.loadtxt(tmp_path / "restored"), scores)
