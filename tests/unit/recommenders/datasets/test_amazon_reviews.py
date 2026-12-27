# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

from recommenders.datasets.amazon_reviews import _data_generating_no_history_expanding


def test_compact_histories_stay_with_their_user(tmp_path):
    """Keep one training row per user and include the last test interaction."""
    source = tmp_path / "interactions"
    source.write_text(
        "train\t1\tA\tI1\t1\tC1\n"
        "train\t1\tA\tI2\t2\tC2\n"
        "train\t1\tA\tI3\t3\tC3\n"
        "valid\t1\tA\tI4\t4\tC4\n"
        "test\t1\tA\tI5\t5\tC5\n"
        "test\t1\tB\tI6\t6\tC6\n"
        "valid\t1\tC\tI7\t7\tC7\n"
        "test\t1\tC\tI8\t8\tC8\n"
    )
    train, valid, test = (tmp_path / name for name in ("train", "valid", "test"))
    _data_generating_no_history_expanding(source, train, valid, test)
    assert train.read_text() == "1\tA\tI3\tC3\t3\tI1,I2\tC1,C2\t1,2\n"
    assert valid.read_text() == "1\tA\tI4\tC4\t4\tI1,I2,I3\tC1,C2,C3\t1,2,3\n"
    assert test.read_text().splitlines() == [
        "1\tA\tI5\tC5\t5\tI1,I2,I3,I4\tC1,C2,C3,C4\t1,2,3,4",
        "1\tC\tI8\tC8\t8\tI7\tC7\t7",
    ]
