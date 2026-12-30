import numpy as np
import pytest
import torch

from perseus.utils import io_utils as io


@pytest.mark.parametrize(
    "target",
    [0, 4],
)
@pytest.mark.parametrize(
    "dtype",
    ["float32", "float16", "bfloat16"],
)
def test_numpy_bins_match_v2(
    tmp_path,
    monkeypatch,
    target,
    dtype,
):
    """
    Verify that NumPy feature rows produce the same shard
    contents as list-based feature rows.
    """

    monkeypatch.setattr(
        io.globals,
        "_shared_out_dir",
        str(tmp_path),
    )

    monkeypatch.setattr(
        io.globals,
        "_shared_manifest_paths",
        None,
    )

    monkeypatch.setattr(
        io,
        "_next_worker_part_name",
        lambda ext: "test.pt",
    )

    # ========================================================
    # Simulate a V2 vectorized candidate feature block.
    # ========================================================

    block = (
        np.arange(
            2 * 3 * 22,
            dtype=np.float32,
        ).reshape(2, 3, 22)
        / 137
    )

    # Include two sequences of different lengths.
    bins = [
        block[0],
        block[1, :1],
    ]

    labels = [
        [1, 0, 1, 0, 1, 0, 1],
        [0, 1, 0, 1, 0, 1, 0],
    ]

    def write(use_numpy):

        rows = [
            {
                "seq_id": str(i),
                "taxon": i + 10,
                "true_taxon": 11,
                "bins": (
                    x
                    if use_numpy
                    else x.tolist()
                ),
                "labels_per_rank": labels[i],
            }
            for i, x in enumerate(bins)
        ]

        io._write_rows_streaming_shards(
            rows,
            target_length=target,
            to_dtype=dtype,
        )

        return torch.load(
            tmp_path / "test.pt",
            weights_only=True,
        )

    # ========================================================
    # Reconstruct the V2 reference behavior.
    # ========================================================

    expected = write(False)

    expected["labels_per_rank"] = torch.stack(
        [
            torch.tensor(
                row,
                dtype=torch.uint8,
            )
            for row in labels
        ]
    )

    # ========================================================
    # V3 behavior.
    # ========================================================

    actual = write(True)

    # ========================================================
    # Compare all tensor and metadata fields.
    # ========================================================

    assert actual.keys() == expected.keys()

    for key, value in expected.items():

        if torch.is_tensor(value):

            torch.testing.assert_close(
                actual[key],
                value,
                rtol=0,
                atol=0,
            )

        else:

            assert actual[key] == value