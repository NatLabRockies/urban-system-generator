"""GeoJSON -> `usg workflow` with a tiny fixture bundle -> URBANopt-BuildStock mapping CSV."""

import json
import shutil

import pandas as pd
import pytest
from click.testing import CliRunner

from usg.cli import cli
from usg.geojson import geojson_to_dataframe
from usg.postprocessor import load_allowed_options, load_required_columns, validate_and_fix_schema
from usg.resources import options_lookup_path

ENV = {"USG_REGISTRY": "", "USG_OFFLINE": "1"}


@pytest.fixture
def project(tmp_path, helpers):
    geojson = tmp_path / "project" / "buildings.json"
    geojson.parent.mkdir()
    shutil.copy(helpers.example_geojson, geojson)
    return geojson


def test_workflow_produces_valid_buildstock_mapping(project, gnn_bundle, tmp_path):
    out = tmp_path / "run" / "uo_buildstock_mapping.csv"
    result = CliRunner().invoke(
        cli,
        ["workflow", "-i", str(project), "-o", str(out), "--model-dir", str(gnn_bundle), "--confidence-report"],
        env=ENV,
    )
    assert result.exit_code == 0, result.output
    assert "URBANopt-BuildStock compatible: Yes" in result.output

    final = pd.read_csv(out, dtype=str, keep_default_na=False, na_values=[""])
    assert len(final) == 77
    required = load_required_columns()
    assert set(required) <= set(final.columns)
    assert list(final.columns[:2]) == ["Feature ID", "Building"]
    _, issues = validate_and_fix_schema(final, load_allowed_options(options_lookup_path()), fix_invalid_values=False)
    assert issues == []
    assert (final["State"] == "MD").all() and (final["ASHRAE IECC Climate Zone 2004"] == "4A").all()
    assert final["City"].str.startswith("MD,").all()
    # GeoJSON inputs are preserved unless a consistency rule changed them, which the audit report must record
    mapped = geojson_to_dataframe(project)
    audit = pd.read_csv(out.parent / "consistency_audit_report.csv", dtype=str, keep_default_na=False)
    fixed = set(zip(audit.loc[audit["status"] == "FIXED", "row_index"].astype(int),
                    audit.loc[audit["status"] == "FIXED", "field"]))
    for column in ("Vintage", "Geometry Foundation Type", "Heating Fuel", "Geometry Building Type RECS"):
        changed = [i for i, (a, b) in enumerate(zip(final[column], mapped[column])) if a != b]
        assert all((i, column) in fixed for i in changed), (column, changed)
    assert final["Vintage"].tolist() == mapped["Vintage"].tolist()
    assert not list(out.parent.glob("*_intermediate.csv")) and not list(out.parent.glob("*_inference_output.csv"))

    manifest = json.loads((out.parent / "run_manifest.json").read_text())
    assert manifest["command"] == "workflow" and manifest["models"][0]["model_id"] == "gnn-MD-2024.2-v1"
    assert manifest["project_context"]["state"] == "MD" and manifest["n_buildings"] == 77
    assert manifest["selection"]["source"] == "bundle_dir"
    post = json.loads((out.parent / "postprocess_report.json").read_text())
    assert post["provenance"] and post["cells"]["model"]["total"] > 0
    assert manifest["postprocess"]["headline"] == post["headline"] and "Post-processing changed" in result.output
    assert (out.parent / "postprocess_changes.csv").exists() and (out.parent / "postprocess_report.html").exists()

    report = json.loads((out.parent / "confidence_report.json").read_text())
    attrs = report["buildings"][0]["confidence"]["attributes"]
    assert attrs["State"]["source"] == "project_context"
    assert attrs["Vintage"]["source"] == "user_provided"
    assert attrs["Heating Fuel"]["source"] == "user_provided"
    # Geometry Garage is no longer guessed for these features: the stock only ever gives a garage to
    # Single-Family Detached, so the user's own building type determines it and the model is not asked.
    assert attrs["Geometry Garage"]["source"] == "user_provided"
    assert attrs["HVAC Heating Type"]["source"].startswith("model_inferred")
    assert attrs["Windows"]["source"] == "postprocess_default"
    assert set(attrs) == set(final.columns) - {"Building"}


def test_workflow_skip_postprocess_with_tabddpm(project, tabddpm_bundle, tmp_path):
    out = tmp_path / "inference.csv"
    result = CliRunner().invoke(
        cli,
        ["workflow", "-i", str(project), "-o", str(out), "-d", str(tabddpm_bundle), "--skip-postprocess",
         "--keep-intermediate", "--samples", "4", "--seed", "7"],
        env=ENV,
    )
    assert result.exit_code == 0, result.output
    df = pd.read_csv(out, dtype=str, keep_default_na=False, na_values=[""])
    assert "Feature ID" not in df.columns and df["Geometry Garage"].notna().all()
    assert (tmp_path / "buildings_intermediate.csv").exists()
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert manifest["n_samples"] == 4 and manifest["seed"] == 7


def test_every_output_cell_is_an_option_urbanopt_accepts(project, gnn_bundle, tmp_path):
    """Direct membership check, deliberately not routed through ``validate_and_fix_schema``.

    The existing conformance assertion calls the validator to judge the validator's own output. That is
    circular, and it hid a real defect: a parameter offering the option ``Void`` made the validator treat
    every void-like spelling as acceptable, so the literal string ``None`` was written through. URBANopt
    matches option strings exactly and failed the whole simulation with "Could not find parameter
    'Geometry Space Combination' and option 'None'" - while the test suite stayed green.

    This asserts the invariant the energy model actually imposes: every cell equals one of the strings in
    options_lookup.tsv, compared directly.
    """
    out = tmp_path / "run" / "uo_buildstock_mapping.csv"
    result = CliRunner().invoke(
        cli, ["workflow", "-i", str(project), "-o", str(out), "--model-dir", str(gnn_bundle)], env=ENV
    )
    assert result.exit_code == 0, result.output

    final = pd.read_csv(out, dtype=str, keep_default_na=False, na_values=[])
    allowed = load_allowed_options(options_lookup_path())
    identifiers = {"Feature ID", "Building"}

    violations = [
        (col, row, value)
        for col in final.columns
        if col not in identifiers and col in allowed
        for row, value in final[col].items()
        if value not in set(allowed[col])
    ]
    assert not violations, (
        f"{len(violations)} cell(s) are not options URBANopt accepts, e.g. "
        + "; ".join(f"row {r} {c}={v!r}" for c, r, v in violations[:5])
    )

    unknown = [c for c in final.columns if c not in allowed and c not in identifiers]
    assert not unknown, f"columns absent from options_lookup.tsv: {unknown}"



def _cell_sources(report_path):
    report = json.loads(report_path.read_text())
    return {
        (str(b["building"]), name): (a.get("source"), a.get("confidence"), a.get("band"))
        for b in report["buildings"]
        for name, a in b["confidence"]["attributes"].items()
    }


def _read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])


def _complete_from_csv(runner, input_csv, out, bundle, project):
    return runner.invoke(
        cli,
        ["complete", "-i", str(input_csv), "-o", str(out), "--model-dir", str(bundle), "-g", str(project),
         "--postprocess"],
        env=ENV,
    )


def test_complete_from_geojson2csv_matches_workflow(project, gnn_bundle, tmp_path):
    """geojson2csv -> complete -g --postprocess gives the workflow's predictions, final values and labels.

    The CSV holds only the mapped columns. complete adds the schema columns before filling what the inputs
    determine, so the model sees the same known values as in a GeoJSON run and predicts the same.
    """
    from usg.bundle import Bundle

    runner = CliRunner()
    workflow_csv = tmp_path / "workflow" / "uo_buildstock_mapping.csv"
    result = runner.invoke(cli, ["workflow", "-i", str(project), "-o", str(workflow_csv), "--model-dir", str(gnn_bundle)],
                           env=ENV)
    assert result.exit_code == 0, result.output

    input_csv = tmp_path / "csv" / "buildings.csv"
    input_csv.parent.mkdir()
    assert runner.invoke(cli, ["geojson2csv", "-i", str(project), "-o", str(input_csv)], env=ENV).exit_code == 0
    assert "Geometry Garage" not in _read(input_csv).columns  # a column the inputs can determine

    complete_csv = tmp_path / "complete" / "uo_buildstock_mapping.csv"
    result = _complete_from_csv(runner, input_csv, complete_csv, gnn_bundle, project)
    assert result.exit_code == 0, result.output
    assert "URBANopt-BuildStock compatible: Yes" in result.output

    pd.testing.assert_frame_equal(_read(complete_csv), _read(workflow_csv), check_like=True)
    model_columns = set(Bundle.open(gnn_bundle, verify="none").schema.names)
    ours, theirs = (_cell_sources(path.parent / "confidence_report.json") for path in (complete_csv, workflow_csv))
    assert {k: v for k, v in ours.items() if k[1] in model_columns} == {
        k: v for k, v in theirs.items() if k[1] in model_columns
    }
    assert not list(complete_csv.parent.glob("*_inference_output.csv"))

    manifest = json.loads((complete_csv.parent / "run_manifest.json").read_text())
    assert manifest["command"] == "complete" and manifest["outputs"]["postprocessed"] is True
    assert manifest["inputs"]["geojson"] == str(project)
    assert manifest["postprocess"]["verdict"] in ("ok", "review")
    assert manifest["location"]["values"]["State"] == "MD"


def test_complete_labels_each_value_by_its_source(project, gnn_bundle, tmp_path):
    """A value the user adds is user input, the project location is project context, and an input the model
    passes through without scoring (here the climate zone, not a column of the tiny model) is user input."""
    from usg.bundle import Bundle

    runner = CliRunner()
    input_csv = tmp_path / "buildings.csv"
    assert runner.invoke(cli, ["geojson2csv", "-i", str(project), "-o", str(input_csv)], env=ENV).exit_code == 0
    df = _read(input_csv)
    vocab = Bundle.open(gnn_bundle, verify="none").schema.column("Heating Fuel").vocab
    edited = str(df.loc[0, "Building"])
    df.loc[0, "Heating Fuel"] = next(v for v in vocab if v != df.loc[0, "Heating Fuel"])
    df.to_csv(input_csv, index=False)

    out = tmp_path / "out" / "uo_buildstock_mapping.csv"
    result = _complete_from_csv(runner, input_csv, out, gnn_bundle, project)
    assert result.exit_code == 0, result.output
    sources = {k: v[0] for k, v in _cell_sources(out.parent / "confidence_report.json").items()}
    assert sources[(edited, "Heating Fuel")] == "user_provided"
    assert {v for (b, c), v in sources.items() if c == "State"} == {"project_context"}
    assert {v for (b, c), v in sources.items() if c == "ASHRAE IECC Climate Zone 2004"} == {"user_provided"}
