"""Extra columns: raw columns the config never reads, appended for readers such as pre-stages."""

import polars as pl
import pytest
from MEDS_extract.config import MessyConfig

from MESSY_synth import GenerationOptions, generate, synthesize

CFG = MessyConfig.parse(
    {
        "etl": {"dataset_name": "Extra", "raw_dataset_version": "1"},
        "visits": {
            "_defaults": {"subject_id": "$pid"},
            "arrival": {"code": "ARRIVAL", "time": '$arrival::"%Y-%m-%d %H:%M:%S"'},
        },
    }
)


def test_extra_columns_are_appended_without_changing_the_planned_columns():
    """The planned columns are identical with and without extra columns; only the new ones differ."""
    base = generate(CFG, GenerationOptions(seed=3))
    extra = {("visits", "age"): "int", ("visits", "weight"): "float", ("visits", "note"): "str"}
    out = generate(CFG, GenerationOptions(seed=3, numeric_ranges={"age": (18, 90)}, extra_columns=extra))

    visits = out.frames["visits"]
    assert visits.columns == [*base.frames["visits"].columns, "age", "weight", "note"]
    assert visits.drop("age", "weight", "note").equals(base.frames["visits"])
    assert visits.schema["age"] == pl.Int64 and visits.schema["weight"] == pl.Float64
    assert visits.schema["note"] == pl.String
    assert visits["age"].is_between(18, 90).all()
    assert visits.select(pl.all().null_count()).row(0)[-3:] == (0, 0, 0)


def test_extra_columns_are_deterministic():
    """The same seed gives the same values; the values are not all equal."""
    options = GenerationOptions(seed=1, extra_columns={("visits", "age"): "int"})
    first = generate(CFG, options).frames["visits"]["age"]
    assert first.equals(generate(CFG, options).frames["visits"]["age"])
    assert first.n_unique() > 1


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({("labs", "age"): "int"}, "no generated table"),
        ({("visits", "arrival"): "int"}, "already generated from the config"),
        ({("visits", "age"): "date"}, "kind 'date'"),
    ],
)
def test_bad_extra_columns_are_rejected(extra, message):
    """An unknown table, a column the config already reads, and an unknown kind all fail loudly."""
    with pytest.raises(ValueError, match=message):
        generate(CFG, GenerationOptions(extra_columns=extra))


def test_synthesize_writes_extra_columns_and_still_validates(tmp_path):
    """The extra column reaches the written file, and the dry run still passes."""
    result = synthesize(CFG, tmp_path, null_fraction=0, extra_columns={("visits", "age"): "int"})
    assert result.ok, result.findings
    assert "age" in pl.read_csv(tmp_path / "visits.csv").columns
