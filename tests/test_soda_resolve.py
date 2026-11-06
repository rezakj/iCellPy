from pathlib import Path

import pytest

from icellpy.soda import _resolve_soda_root, open_soda


def test_resolve_missing():
    with pytest.raises(FileNotFoundError):
        _resolve_soda_root("/no/such/project.soda")


def test_open_minimal_soda(tmp_path: Path):
    root = tmp_path / "demo.soda"
    (root / "metadata").mkdir(parents=True)
    (root / "modalities" / "rna" / "assays" / "data").mkdir(parents=True)
    (root / "soda.json").write_text(
        '{"format":"SODA","schema_version":"1.0.0","project_name":"demo"}'
    )
    (root / "metadata" / "cell_data.tsv").write_text(
        "cell_id\tsample_id\nc1\ts1\nc2\ts1\n"
    )
    (root / "metadata" / "sample_data.tsv").write_text("sample_id\ns1\n")
    obj = open_soda(root)
    assert obj.n_cells == 2
    assert obj.n_samples == 1
    assert "rna" in obj.modalities
