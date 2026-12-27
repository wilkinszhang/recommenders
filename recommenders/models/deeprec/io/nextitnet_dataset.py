# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

"""Right-aligned histories and per-position targets for NextItNet."""

import numpy as np

from recommenders.models.deeprec.io.sequential_dataset import SequentialDataset

__all__ = ["NextItNetDataset"]


class NextItNetDataset(SequentialDataset):
    """Read the same eight columns as SequentialDataset, once per history.

    During training the candidate arrays are [batch, time, 1 + negatives].
    Each group starts with the following item, or the row's target at the last
    position. Evaluation uses one candidate per row and preserves file order.
    """

    def _convert_data(
        self,
        label_list,
        user_list,
        item_list,
        item_cate_list,
        item_history_batch,
        item_cate_history_batch,
        time_list,
        time_diff_list,
        time_from_first_action_list,
        time_to_now_list,
        batch_num_ngs,
    ):
        if batch_num_ngs and (len(item_list) < 5 or len(set(item_list)) < 2):
            # The shared loader skips small training batches. With only one
            # distinct target there is no valid negative for the last step.
            return None

        # Use the shared truncation and padding without repeating histories for
        # negatives. Rotate the trailing padding to the front for causal decoding.
        batch = super()._convert_data(
            label_list,
            user_list,
            item_list,
            item_cate_list,
            item_history_batch,
            item_cate_history_batch,
            time_list,
            time_diff_list,
            time_from_first_action_list,
            time_to_now_list,
            batch_num_ngs=0,
        )
        lengths = batch["mask"].sum(axis=1, keepdims=True, dtype=np.int64)
        indices = (np.arange(self.max_seq_length) + lengths) % self.max_seq_length
        for key in (
            "item_history",
            "item_cate_history",
            "mask",
            "time_diff",
            "time_from_first_action",
            "time_to_now",
        ):
            batch[key] = np.take_along_axis(batch[key], indices, axis=1)

        if not batch_num_ngs:
            return batch

        items, cates = batch["items"], batch["cates"]
        positives = np.column_stack((batch["item_history"][:, 1:], items))
        categories = np.column_stack((batch["item_cate_history"][:, 1:], cates))

        # Sample uniformly from batch rows, excluding every occurrence of the
        # positive item. Skipping its sorted interval avoids rejection loops.
        order = np.argsort(items)
        sorted_items = items[order]
        start = np.searchsorted(sorted_items, positives, side="left")
        stop = np.searchsorted(sorted_items, positives, side="right")
        excluded = (stop - start)[..., None]
        draws = np.random.randint(
            len(items) - excluded, size=(*positives.shape, batch_num_ngs)
        )
        negatives = order[draws + (draws >= start[..., None]) * excluded]

        batch["items"] = np.concatenate(
            (positives[..., None], items[negatives]), axis=-1
        )
        batch["cates"] = np.concatenate(
            (categories[..., None], cates[negatives]), axis=-1
        )
        # The original loss includes every fixed-width position, including PAD.
        batch["labels"] = np.zeros_like(batch["items"], dtype=np.float32)
        batch["labels"][..., 0] = 1.0
        return batch
