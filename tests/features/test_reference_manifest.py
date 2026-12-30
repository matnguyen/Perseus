import json
from pathlib import Path


def test_reference_manifest_consistency():
    """Ensure the reference manifest matches committed shards."""

    repo_root = Path(__file__).resolve().parents[2]

    shard_dir = (
        repo_root
        / "tests"
        / "test_data"
        / "test_shards"
    )

    manifest_path = shard_dir / "manifest.json"

    assert manifest_path.is_file()

    with manifest_path.open() as handle:
        manifest = json.load(handle)

    outputs = manifest["outputs"]

    assert outputs, "Reference manifest contains no shards"

    assert len(outputs) == len(set(outputs)), (
        "Reference manifest contains duplicate shards"
    )

    expected = set(outputs)

    actual = {
        path.name
        for path in shard_dir.glob("*.pt")
    }

    missing = expected - actual
    unlisted = actual - expected

    assert not missing, (
        f"Missing reference shards: {sorted(missing)}"
    )

    assert not unlisted, (
        f"Unlisted reference shards: {sorted(unlisted)}"
    )