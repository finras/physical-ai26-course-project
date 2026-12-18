import importlib.util
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq

path = Path(__file__).resolve().parents[1] / "scripts/datagen/parquet_recovery.py"
spec = importlib.util.spec_from_file_location("parquet_recovery", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def example_table():
    return pa.table({
        "state": pa.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]], type=pa.list_(pa.float32(), 3)),
        "index": pa.array([0, 1, 2], type=pa.int64()),
    })


def test_recover_unclosed_writer_without_losing_row_groups(tmp_path):
    table = example_table()
    template, source, output = [tmp_path / name for name in ["template.parquet", "open.parquet", "recovered.parquet"]]
    pq.write_table(table, template)
    writer = pq.ParquetWriter(source, table.schema)
    try:
        writer.write_table(table)
        writer.write_table(table)
        original = source.read_bytes()
        report = module.recover_recording_shard(source, template, output)
        assert report["rows"] == 6 and report["row_groups_recovered"] == 2
        assert pq.read_table(output).equals(pa.concat_tables([table, table]))
        assert source.read_bytes() == original
    finally:
        writer.close()


def test_partial_data_page_is_refused(tmp_path):
    table = example_table()
    template, source, output = [tmp_path / name for name in ["template", "broken", "out"]]
    pq.write_table(table, template)
    raw = template.read_bytes()
    footer_size = int.from_bytes(raw[-8:-4], "little")
    source.write_bytes(raw[:-8-footer_size-1])
    with pytest.raises(ValueError):
        module.recover_recording_shard(source, template, output)
    assert not output.exists()


def test_existing_output_is_never_overwritten(tmp_path):
    output = tmp_path / "out"
    output.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        module.recover_recording_shard(tmp_path / "none", tmp_path / "none2", output)
    assert output.read_bytes() == b"keep"
