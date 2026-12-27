# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

"""NextItNet for next-item recommendation in PyTorch."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from recommenders.models.deeprec.io.nextitnet_dataset import NextItNetDataset
from recommenders.models.deeprec.models.sequential.pytorch.sequential_base import (
    SequentialBaseModel,
)

__all__ = ["NextItNetModel"]


class _ResidualBlock(nn.Module):
    """Causal bottleneck block with normalization over channels at each step."""

    def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        hidden = channels // 2
        self.left_padding = (kernel_size - 1) * dilation
        self.norm1 = nn.LayerNorm(channels, eps=1e-8)
        self.norm2 = nn.LayerNorm(hidden, eps=1e-8)
        self.norm3 = nn.LayerNorm(hidden, eps=1e-8)
        # A width-one convolution is a linear map at each sequence position.
        self.reduce = nn.Linear(channels, hidden)
        self.conv = nn.Conv1d(hidden, hidden, kernel_size, dilation=dilation)
        self.expand = nn.Linear(hidden, channels)
        for layer in (self.reduce, self.conv, self.expand):
            nn.init.trunc_normal_(layer.weight, std=0.02, a=-0.04, b=0.04)
            nn.init.zeros_(layer.bias)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        x = self.reduce(F.relu(self.norm1(history)))
        x = F.relu(self.norm2(x)).transpose(1, 2)
        x = self.conv(F.pad(x, (self.left_padding, 0))).transpose(1, 2)
        return history + self.expand(F.relu(self.norm3(x)))


class NextItNetModel(SequentialBaseModel):
    """Rank candidates using a stack of dilated causal convolutions.

    Training scores the next item at each position in one pass over the
    history. At evaluation time only the final position scores a candidate.

    :Citation:

        F. Yuan et al., "A Simple Convolutional Generative Network for Next
        Item Recommendation", WSDM, 2019.
    """

    dataset_class = NextItNetDataset

    def __init__(
        self,
        user_vocab: str,
        item_vocab: str,
        cate_vocab: str,
        max_seq_length: int = 50,
        min_seq_length: int = 3,
        item_embedding_dim: int = 32,
        cate_embedding_dim: int = 8,
        user_embedding_dim: int = 16,
        dilations: list[int] | None = None,
        kernel_size: int = 3,
        layer_sizes: list[int] | None = None,
        activation: list[str] | None = None,
        dropout: list[float] | None = None,
        user_dropout: bool = True,
        enable_BN: bool = True,
        init_method: str = "tnormal",
        init_value: float = 0.01,
        seed: int | None = None,
    ) -> None:
        """Build the encoder and scoring network.

        Args:
            user_vocab, item_vocab, cate_vocab (str): Paths to vocabulary pickles.
            max_seq_length (int): Number of recent history positions to retain.
            min_seq_length (int): Skip shorter histories when reading data.
            item_embedding_dim, cate_embedding_dim, user_embedding_dim (int):
                Embedding sizes.
            dilations (list[int]): Spacing between taps in each residual block.
                Defaults to [1, 2, 4, 1, 2, 4].
            kernel_size (int): Width of each dilated convolution.
            layer_sizes (list[int]): Hidden sizes of the prediction network.
            activation (list[str]): Activation per hidden layer.
            dropout (list[float]): Dropout rate per hidden layer.
            user_dropout (bool): Apply dropout in the prediction network.
            enable_BN (bool): Use batch normalization in the prediction network.
            init_method (str): Initialization for embeddings and prediction weights.
            init_value (float): Scale for the selected initialization method.
            seed (int): Random seed.
        """
        if dilations is None:
            dilations = [1, 2, 4, 1, 2, 4]
        if not dilations or any(d < 1 for d in dilations):
            raise ValueError("dilations must contain positive integers")
        if kernel_size < 1 or max_seq_length < 1:
            raise ValueError("kernel_size and max_seq_length must be positive")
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
        self.dilations = dilations
        self.kernel_size = kernel_size
        self._finalize()

    def _build_seq_graph(self) -> int:
        channels = self.item_embedding_dim + self.cate_embedding_dim
        self.blocks = nn.Sequential(
            *(_ResidualBlock(channels, self.kernel_size, d) for d in self.dilations)
        )
        return 2 * channels

    def _seq_forward(self, batch: dict) -> torch.Tensor:
        history = torch.cat(
            [self.item_history_embedding, self.cate_history_embedding], dim=-1
        )
        encoded = self.blocks(history)
        targets = self.target_item_embedding
        if targets.ndim == 2:
            return torch.cat([encoded[:, -1], targets], dim=-1)

        # Encode each history once. Keep candidates adjacent for the group's
        # softmax, then flatten [batch, time, group] for the shared scoring head.
        context = encoded.unsqueeze(2).expand_as(targets)
        return torch.cat([context, targets], dim=-1).flatten(0, 2)
