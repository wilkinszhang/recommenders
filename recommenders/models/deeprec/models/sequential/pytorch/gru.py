# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

"""PyTorch GRU for sequential recommendation."""

from __future__ import annotations

import torch
from torch import nn

from recommenders.models.deeprec.models.sequential.pytorch.sequential_base import (
    SequentialBaseModel,
)

__all__ = ["GRUModel"]


class GRUModel(SequentialBaseModel):
    """Score candidates using the final GRU state of a user's review history.

    Each recurrent step takes the item and category embeddings of one past
    interaction. The prediction network combines the last valid state with
    the candidate's item and category embeddings.

    :Citation:

        K. Cho et al., "Learning Phrase Representations using RNN Encoder-Decoder
        for Statistical Machine Translation", EMNLP, 2014.
    """

    def __init__(
        self,
        user_vocab: str,
        item_vocab: str,
        cate_vocab: str,
        max_seq_length: int = 50,
        min_seq_length: int = 1,
        item_embedding_dim: int = 32,
        cate_embedding_dim: int = 8,
        user_embedding_dim: int = 16,
        hidden_size: int = 40,
        layer_sizes: list[int] | None = None,
        activation: list[str] | None = None,
        dropout: list[float] | None = None,
        user_dropout: bool = True,
        enable_BN: bool = True,
        init_method: str = "tnormal",
        init_value: float = 0.01,
        seed: int | None = None,
    ) -> None:
        """Build the GRU encoder and prediction network.

        Args:
            user_vocab, item_vocab, cate_vocab (str): Paths to vocabulary pickles.
            max_seq_length (int): Maximum number of recent interactions to keep.
            min_seq_length (int): Minimum history length to include.
            item_embedding_dim, cate_embedding_dim, user_embedding_dim (int):
                Embedding sizes.
            hidden_size (int): Number of GRU units.
            layer_sizes (list[int]): Hidden sizes of the prediction network.
            activation (list[str]): Activation for each hidden layer.
            dropout (list[float]): Dropout rate for each hidden layer.
            user_dropout (bool): Apply dropout in the prediction network.
            enable_BN (bool): Use batch normalization in the prediction network.
            init_method (str): Initialization for embeddings and prediction weights.
                The GRU uses Glorot uniform initialization.
            init_value (float): Scale for the selected initialization method.
            seed (int): Random seed.
        """
        if hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        super().__init__(
            user_vocab=user_vocab,
            item_vocab=item_vocab,
            cate_vocab=cate_vocab,
            max_seq_length=max_seq_length,
            item_embedding_dim=item_embedding_dim,
            cate_embedding_dim=cate_embedding_dim,
            user_embedding_dim=user_embedding_dim,
            layer_sizes=layer_sizes,
            activation=activation,
            dropout=dropout,
            user_dropout=user_dropout,
            enable_BN=enable_BN,
            init_method=init_method,
            init_value=init_value,
            seed=seed,
        )
        self.min_seq_length = min_seq_length
        self.hidden_size = hidden_size
        self._finalize()

    def _build_seq_graph(self) -> int:
        width = self.item_embedding_dim + self.cate_embedding_dim + self.hidden_size
        self.gates = nn.Linear(width, 2 * self.hidden_size)
        self.candidate = nn.Linear(width, self.hidden_size)
        nn.init.xavier_uniform_(self.gates.weight)
        nn.init.ones_(self.gates.bias)
        nn.init.xavier_uniform_(self.candidate.weight)
        nn.init.zeros_(self.candidate.bias)
        return width

    def _seq_forward(self, batch: dict) -> torch.Tensor:
        history = torch.cat(
            [self.item_history_embedding, self.cate_history_embedding], dim=-1
        )
        state = history.new_zeros(history.size(0), self.hidden_size)
        lengths = batch["mask"].sum(dim=1, keepdim=True)
        # Histories are left-aligned. Skip the common padding suffix, retaining
        # one step for an all-padding batch so gradients are defined and zero.
        if lengths.numel() and not lengths.is_meta:
            history = history[:, : max(1, int(lengths.max().item()))]

        for step, x in enumerate(history.unbind(dim=1)):
            gates = self.gates(torch.cat([x, state], dim=-1))
            reset, update = gates.sigmoid().chunk(2, dim=-1)
            # TF's GRUCell resets the state before the candidate projection.
            # nn.GRU applies the reset gate after the recurrent projection.
            candidate = self.candidate(torch.cat([x, reset * state], dim=-1)).tanh()
            next_state = update * state + (1 - update) * candidate
            state = torch.where(step < lengths, next_state, state)

        return torch.cat([state, self.target_item_embedding], dim=-1)
