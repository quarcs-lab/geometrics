"""Tests for the private geometry infrastructure (geometrics._geo).

Known-answer contiguity assertions use a locally built lattice whose cell edges are
exactly representable in binary floating point (step 0.125), so shared boundaries are
exact and queen contiguity is well defined.
"""

from __future__ import annotations

import shutil

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, Polygon, box

from geometrics._geo import (
    _align_cross_section,
    _align_panel_long,
    _align_panel_wide,
    _restrict_weights,
    ensure_metric_crs,
    read_gdf,
    resolve_gdf_entity,
)
from geometrics._validation import GeometricsWarning


def _clean_lattice(side: int = 8, step: float = 0.125) -> gpd.GeoDataFrame:
    """A lattice with exactly representable edges (queen contiguity is exact)."""
    cells, ids = [], []
    for row in range(side):
        for col in range(side):
            x0 = 78.0 + col * step
            y0 = 20.0 + row * step
            cells.append(box(x0, y0, x0 + step, y0 + step))
            ids.append(f"u{row * side + col:02d}")
    return gpd.GeoDataFrame({"unit": ids}, geometry=cells, crs="EPSG:4326")


def _queen_w(gdf: gpd.GeoDataFrame):
    from libpysal.weights import Queen

    w = Queen.from_dataframe(
        gdf, ids=list(gdf["unit"]), use_index=False, silence_warnings=True
    )
    w.transform = "r"
    return w


# --- read_gdf --------------------------------------------------------------------


def test_read_gdf_geodataframe_passthrough(grid_gdf):
    out = read_gdf(grid_gdf)
    assert out is not grid_gdf
    assert out.attrs["geometrics_geo"] == {"entity": "unit", "entity_name": None}
    assert "geometrics_geo" not in grid_gdf.attrs  # the source is never mutated
    assert list(out["unit"]) == list(grid_gdf["unit"])


def test_read_gdf_roundtrip_geojson(grid_gdf, tmp_path):
    path = tmp_path / "grid.geojson"
    grid_gdf.to_file(path)
    out = read_gdf(path)
    assert len(out) == len(grid_gdf)
    assert out.crs is not None
    assert out.attrs["geometrics_geo"]["entity"] == "unit"


def test_read_gdf_roundtrip_gpkg(grid_gdf, tmp_path):
    path = tmp_path / "grid.gpkg"
    grid_gdf.to_file(path, driver="GPKG")
    out = read_gdf(path)
    assert len(out) == len(grid_gdf)
    assert out.attrs["geometrics_geo"]["entity"] == "unit"


def test_read_gdf_roundtrip_zipped_shapefile(grid_gdf, tmp_path):
    shp_dir = tmp_path / "shp"
    shp_dir.mkdir()
    grid_gdf.to_file(shp_dir / "grid.shp")
    archive = shutil.make_archive(str(tmp_path / "grid"), "zip", root_dir=shp_dir)
    out = read_gdf(archive)
    assert len(out) == len(grid_gdf)
    assert set(out["unit"]) == set(grid_gdf["unit"])


def test_read_gdf_missing_crs_errors_and_declares(grid_gdf):
    naked = gpd.GeoDataFrame(
        {"unit": list(grid_gdf["unit"])}, geometry=list(grid_gdf.geometry)
    )
    assert naked.crs is None
    with pytest.raises(ValueError, match="crs"):
        read_gdf(naked)
    out = read_gdf(naked, crs="EPSG:4326")
    assert out.crs is not None
    assert out.crs.to_epsg() == 4326


def test_read_gdf_duplicate_ids_error():
    gdf = gpd.GeoDataFrame(
        {"unit": ["a", "a", "b"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(2, 0, 3, 1)],
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="duplicate"):
        read_gdf(gdf)


def test_read_gdf_entity_resolution_sole_column():
    gdf = gpd.GeoDataFrame(
        {"whatever": ["x", "y"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:4326",
    )
    out = read_gdf(gdf)
    assert out.attrs["geometrics_geo"]["entity"] == "whatever"


def test_read_gdf_entity_resolution_by_name_hint():
    gdf = gpd.GeoDataFrame(
        {"region": ["x", "y"], "value": [1.0, 2.0]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:4326",
    )
    out = read_gdf(gdf)
    assert out.attrs["geometrics_geo"]["entity"] == "region"


def test_read_gdf_entity_unresolvable_lists_columns():
    gdf = gpd.GeoDataFrame(
        {"foo": ["x", "y"], "bar": [1.0, 2.0]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="foo"):
        read_gdf(gdf)


def test_read_gdf_explicit_entity_wins_and_validates():
    gdf = gpd.GeoDataFrame(
        {"region": ["x", "y"], "code": ["1", "2"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:4326",
    )
    out = read_gdf(gdf, entity="code", entity_name="region")
    assert out.attrs["geometrics_geo"] == {"entity": "code", "entity_name": "region"}
    with pytest.raises(KeyError, match="nope"):
        read_gdf(gdf, entity="nope")
    with pytest.raises(KeyError, match="nope"):
        read_gdf(gdf, entity="code", entity_name="nope")


def test_read_gdf_empty_geometry_names_ids():
    gdf = gpd.GeoDataFrame(
        {"unit": ["a", "b"]},
        geometry=[box(0, 0, 1, 1), Polygon()],
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="b"):
        read_gdf(gdf)


def test_read_gdf_repairs_invalid_geometry_with_warning():
    bowtie = Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])  # self-intersecting
    gdf = gpd.GeoDataFrame(
        {"unit": ["a", "b"]}, geometry=[bowtie, box(2, 0, 3, 1)], crs="EPSG:4326"
    )
    assert not gdf.geometry.is_valid.all()
    with pytest.warns(GeometricsWarning, match="repaired"):
        out = read_gdf(gdf)
    assert out.geometry.is_valid.all()


def test_read_gdf_rejects_bad_inputs(tmp_path):
    with pytest.raises(TypeError, match="GeoDataFrame"):
        read_gdf(42)
    with pytest.raises(ValueError, match="format"):
        read_gdf(tmp_path / "data.csv")
    with pytest.raises(ValueError, match="not found"):
        read_gdf(tmp_path / "missing.geojson")


# --- resolve_gdf_entity ------------------------------------------------------------


def test_resolve_gdf_entity_explicit_attrs_sole(grid_gdf):
    assert resolve_gdf_entity(grid_gdf, "unit") == "unit"
    with pytest.raises(KeyError, match="nope"):
        resolve_gdf_entity(grid_gdf, "nope")
    assert resolve_gdf_entity(grid_gdf) == "unit"  # sole non-geometry column
    tagged = read_gdf(grid_gdf)
    assert resolve_gdf_entity(tagged) == "unit"  # stored attrs


def test_resolve_gdf_entity_unresolvable():
    gdf = gpd.GeoDataFrame(
        {"a": [1], "b": [2]}, geometry=[Point(0, 0)], crs="EPSG:4326"
    )
    with pytest.raises(ValueError, match="entity"):
        resolve_gdf_entity(gdf)


# --- ensure_metric_crs --------------------------------------------------------------


def test_ensure_metric_crs_auto_projects_with_one_time_warning(grid_gdf, monkeypatch):
    monkeypatch.setattr("geometrics._geo._UTM_WARNED", False)
    with pytest.warns(GeometricsWarning, match="UTM"):
        out = ensure_metric_crs(grid_gdf, "auto", func="test")
    assert out.crs.is_projected
    # second call: the advisory is one-time
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("error", GeometricsWarning)
        out2 = ensure_metric_crs(grid_gdf, "auto", func="test")
    assert out2.crs.is_projected


def test_ensure_metric_crs_none_and_explicit(grid_gdf):
    assert ensure_metric_crs(grid_gdf, None) is grid_gdf
    out = ensure_metric_crs(grid_gdf, "EPSG:7755")
    assert out.crs.to_epsg() == 7755
    projected = ensure_metric_crs(out, "auto")  # already metric: pass through
    assert projected.crs.to_epsg() == 7755


def test_ensure_metric_crs_requires_declared_crs(grid_gdf):
    naked = gpd.GeoDataFrame({"unit": ["a"]}, geometry=[box(0, 0, 1, 1)])
    with pytest.raises(ValueError, match="CRS"):
        ensure_metric_crs(naked, "auto")


# --- _align_cross_section ------------------------------------------------------------


def _two_period_frame(ids: list[str]) -> pd.DataFrame:
    n = len(ids)
    return pd.DataFrame(
        {
            "unit": ids * 2,
            "year": [2000] * n + [2005] * n,
            "v": np.arange(2 * n, dtype=float),
        }
    )


def test_align_cross_section_gdf_order_and_latest_period(grid_gdf):
    ids = list(grid_gdf["unit"])
    df = _two_period_frame(ids)
    shuffled = df.sample(frac=1.0, random_state=7)  # order must not matter
    cs, w_out, info = _align_cross_section(
        shuffled, grid_gdf, ["v"], entity="unit", time="year", func="test"
    )
    assert list(cs["unit"]) == ids  # rows in gdf order
    assert info["period"] == 2005
    assert any("latest period" in note for note in info["notes"])
    assert info["n"] == 64
    assert info["dropped"] == 0
    assert w_out is None
    # the values are the 2005 values, aligned per unit
    expected = {u: 64.0 + i for i, u in enumerate(ids)}
    assert list(cs["v"]) == [expected[u] for u in ids]


def test_align_cross_section_explicit_and_bad_period(grid_gdf):
    df = _two_period_frame(list(grid_gdf["unit"]))
    _cs, _, info = _align_cross_section(
        df, grid_gdf, ["v"], entity="unit", time="year", period=2000, func="test"
    )
    assert info["period"] == 2000
    assert not any("latest" in n for n in info["notes"])
    with pytest.raises(ValueError, match="2000"):
        _align_cross_section(
            df, grid_gdf, ["v"], entity="unit", time="year", period=1999, func="test"
        )


def test_align_cross_section_duplicates_keep_first(grid_gdf):
    df = _two_period_frame(list(grid_gdf["unit"]))
    dup = pd.concat([df, df.iloc[[64]]], ignore_index=True)  # duplicate u00/2005
    cs, _, info = _align_cross_section(
        dup, grid_gdf, ["v"], entity="unit", time="year", func="test"
    )
    assert len(cs) == 64
    assert any("duplicate" in note for note in info["notes"])


def test_align_cross_section_zero_overlap_raises_with_samples(grid_gdf):
    df = _two_period_frame([f"x{i:02d}" for i in range(64)])
    with pytest.raises(ValueError, match="x00"):
        _align_cross_section(
            df, grid_gdf, ["v"], entity="unit", time="year", func="test"
        )


def test_align_cross_section_string_normalization_retry(grid_gdf):
    ids = [f"{u} " for u in grid_gdf["unit"]]  # e.g. 'u01 ' with trailing space
    df = _two_period_frame(ids)
    with pytest.warns(GeometricsWarning, match="normalization"):
        cs, _, info = _align_cross_section(
            df, grid_gdf, ["v"], entity="unit", time="year", func="test"
        )
    assert info["n"] == 64
    assert list(cs["unit"]) == list(grid_gdf["unit"])


def test_align_cross_section_match_accounting_warns(grid_gdf):
    ids = list(grid_gdf["unit"])
    df = _two_period_frame([*ids[:60], "z1", "z2", "z3", "z4"])
    with pytest.warns(GeometricsWarning, match="unmatched"):
        cs, _, info = _align_cross_section(
            df, grid_gdf, ["v"], entity="unit", time="year", func="test"
        )
    assert info["n"] == 60
    assert list(cs["unit"]) == ids[:60]


def test_align_cross_section_nan_subsets_and_restandardizes_w():
    gdf = _clean_lattice()
    w = _queen_w(gdf)
    df = _two_period_frame(list(gdf["unit"]))
    df.loc[(df["unit"] == "u10") & (df["year"] == 2005), "v"] = np.nan
    with pytest.warns(GeometricsWarning, match="missing"):
        cs, w_out, info = _align_cross_section(
            df, gdf, ["v"], entity="unit", time="year", w=w, func="test"
        )
    assert len(cs) == 63
    assert w_out.n == 63  # w shrank with the dropped row
    assert "u10" not in w_out.id_order
    assert list(w_out.id_order) == list(cs["unit"])
    row_sums = [sum(w_out.weights[i]) for i in w_out.id_order]
    assert np.allclose(row_sums, 1.0)  # still row-standardized
    assert any("restricted" in note for note in info["notes"])
    assert info["dropped"] == 1
    assert w.n == 64  # the original W is untouched


def test_align_cross_section_min_obs_and_missing_column(grid_gdf):
    df = _two_period_frame(list(grid_gdf["unit"]))
    with pytest.raises(KeyError, match="nope"):
        _align_cross_section(
            df, grid_gdf, ["nope"], entity="unit", time="year", func="test"
        )
    df["v"] = np.nan
    with (
        pytest.warns(GeometricsWarning, match="missing"),
        pytest.raises(ValueError, match="at least"),
    ):
        _align_cross_section(
            df, grid_gdf, ["v"], entity="unit", time="year", min_obs=5, func="test"
        )


def test_align_cross_section_no_time_is_pure_cross_section(grid_gdf):
    ids = list(grid_gdf["unit"])
    df = pd.DataFrame({"unit": ids, "v": np.arange(64.0)})
    _cs, _, info = _align_cross_section(df, grid_gdf, ["v"], entity="unit", func="test")
    assert info["period"] is None
    assert info["n"] == 64


# --- _align_panel_wide ---------------------------------------------------------------


def test_align_panel_wide_shape_and_order(convergence_panel, grid_gdf, grid_w):
    values, ids, periods, info = _align_panel_wide(
        convergence_panel,
        grid_gdf,
        "gdppc",
        w=grid_w,
        entity="unit",
        time="year",
        func="test",
    )
    assert values.shape == (64, 6)
    assert ids == list(grid_w.id_order)
    assert periods == [2000, 2001, 2002, 2003, 2004, 2005]
    assert info["n"] == 64
    assert info["n_periods"] == 6
    # spot-check a value against the long panel
    mask = (convergence_panel["unit"] == ids[0]) & (
        convergence_panel["year"] == periods[0]
    )
    expected = convergence_panel.loc[mask, "gdppc"].iloc[0]
    assert values[0, 0] == pytest.approx(expected)


def test_align_panel_wide_unbalanced_raises(convergence_panel, grid_gdf, grid_w):
    broken = convergence_panel.drop(convergence_panel.index[3])
    victim = convergence_panel.iloc[3]["unit"]
    with pytest.raises(ValueError, match="balanced"):
        try:
            _align_panel_wide(
                broken,
                grid_gdf,
                "gdppc",
                w=grid_w,
                entity="unit",
                time="year",
                func="test",
            )
        except ValueError as err:
            assert str(victim) in str(err)
            raise


def test_align_panel_wide_validates_var(convergence_panel, grid_gdf, grid_w):
    with pytest.raises(KeyError, match="nope"):
        _align_panel_wide(
            convergence_panel,
            grid_gdf,
            "nope",
            w=grid_w,
            entity="unit",
            time="year",
            func="test",
        )
    df = convergence_panel.assign(label=lambda d: d["unit"].astype(str))
    with pytest.raises(TypeError, match="numeric"):
        _align_panel_wide(
            df, grid_gdf, "label", w=grid_w, entity="unit", time="year", func="test"
        )


def test_align_panel_wide_duplicates_keep_first(convergence_panel, grid_gdf, grid_w):
    dup = pd.concat([convergence_panel, convergence_panel.iloc[[0]]], ignore_index=True)
    values, _, _, info = _align_panel_wide(
        dup, grid_gdf, "gdppc", w=grid_w, entity="unit", time="year", func="test"
    )
    assert values.shape == (64, 6)
    assert any("duplicate" in note for note in info["notes"])


# --- _restrict_weights / _align_panel_long ------------------------------------------


def test_restrict_weights_is_a_no_op_for_the_same_order():
    w = _queen_w(_clean_lattice(4))
    out, note = _restrict_weights(w, list(w.id_order))
    assert out is w
    assert note is None


def test_restrict_weights_keeps_edge_values_and_restandardizes():
    from libpysal.weights import W

    neighbors = {"a": ["b", "c"], "b": ["a", "c"], "c": ["a", "b"]}
    values = {"a": [1.0, 3.0], "b": [1.0, 2.0], "c": [3.0, 2.0]}
    w = W(neighbors, values, id_order=["a", "b", "c"])
    w.transform = "r"
    out, note = _restrict_weights(w, ["c", "b"])
    assert note is not None
    assert list(out.id_order) == ["c", "b"]
    assert out.transform.lower() == "r"
    assert dict(
        zip(out.neighbors["b"], out.transformations["O"]["b"], strict=True)
    ) == {"c": 2.0}
    full, _ = out.full()
    np.testing.assert_allclose(full.sum(axis=1), 1.0)


def test_restricted_weights_restate_their_unit_count(grid_gdf):
    from geometrics import make_weights

    w = make_weights(grid_gdf, method="queen")
    assert w.geometrics_meta["spec"].endswith(f", n={w.n}")
    kept = list(w.id_order)[:-3]
    out, _ = _restrict_weights(w, kept)
    assert out.geometrics_meta["n"] == w.n - 3
    assert out.geometrics_meta["spec"].endswith(f", n={w.n - 3} of {w.n}")
    assert w.geometrics_meta["spec"].endswith(f", n={w.n}")  # the input is untouched


def _long_panel(ids: list[str], periods=(2001, 2002, 2003)) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = [
        {"unit": u, "year": t, "y": rng.normal(), "x": rng.normal()}
        for t in periods
        for u in ids
    ]
    return pd.DataFrame(rows)


def test_align_panel_long_orders_by_time_then_weights():
    gdf = _clean_lattice(4)
    w = _queen_w(gdf)
    df = _long_panel(list(gdf["unit"])).sample(frac=1.0, random_state=1)
    panel, w_out, info = _align_panel_long(
        df, ["y", "x"], w=w, gdf=gdf, entity="unit", time="year"
    )
    assert w_out is w
    assert info["n"] == 16 and info["n_periods"] == 3
    assert info["dropped"] == [] and info["islands"] == []
    assert list(panel.columns) == ["unit", "year", "y", "x"]
    assert panel["year"].tolist() == [2001] * 16 + [2002] * 16 + [2003] * 16
    assert panel["unit"].tolist()[:16] == list(w.id_order)
    assert panel["unit"].tolist()[16:32] == list(w.id_order)


def test_align_panel_long_balances_by_dropping_gapped_units():
    gdf = _clean_lattice(4)
    w = _queen_w(gdf)
    df = _long_panel(list(gdf["unit"]))
    df = df.drop(index=df.index[(df["unit"] == "u05") & (df["year"] == 2002)])
    df.loc[(df["unit"] == "u09") & (df["year"] == 2003), "x"] = np.nan
    with pytest.warns(GeometricsWarning, match="balanced the panel by dropping 2"):
        panel, w_out, info = _align_panel_long(
            df, ["y", "x"], w=w, entity="unit", time="year"
        )
    assert info["dropped"] == ["u05", "u09"]
    assert w_out.n == 14 == info["n"]
    assert "u05" not in w_out.id_order
    full, _ = w_out.full()
    np.testing.assert_allclose(full.sum(axis=1), 1.0)
    assert len(panel) == 14 * 3
    assert any("balanced" in n for n in info["notes"])


def test_align_panel_long_duplicates_outsiders_and_key_normalization():
    gdf = _clean_lattice(3)
    w = _queen_w(gdf)
    df = _long_panel(list(gdf["unit"]))
    outsider = df.iloc[[0]].assign(unit="zz")
    with pytest.warns(GeometricsWarning) as rec:
        panel, _, info = _align_panel_long(
            pd.concat([df, df.iloc[[0]], outsider], ignore_index=True),
            ["y"],
            w=w,
            entity="unit",
            time="year",
        )
    messages = [str(r.message) for r in rec]
    assert any("dropped 1 exact duplicate" in m for m in messages)
    assert any("ignored 1" in m for m in messages)
    assert any("duplicate" in n for n in info["notes"])
    assert len(panel) == len(df)
    # Duplicates that disagree on a used column are a data error, not a choice.
    clash = df.iloc[[0]].assign(y=999.0)
    with pytest.raises(ValueError, match="different values"):
        _align_panel_long(
            pd.concat([df, clash], ignore_index=True),
            ["y"],
            w=w,
            entity="unit",
            time="year",
        )
    # A disagreement in a column the model does not use is harmless.
    other = df.iloc[[0]].assign(x=999.0)
    with pytest.warns(GeometricsWarning, match="exact duplicate"):
        _align_panel_long(
            pd.concat([df, other], ignore_index=True),
            ["y"],
            w=w,
            entity="unit",
            time="year",
        )
    padded = _long_panel(list(gdf["unit"])).assign(unit=lambda d: " " + d["unit"] + " ")
    with pytest.warns(GeometricsWarning, match="string normalization"):
        panel, _, _ = _align_panel_long(padded, ["y"], w=w, entity="unit", time="year")
    assert set(panel["unit"]) == set(w.id_order)


def test_ordered_periods_sort_by_value_and_report_spacing():
    from geometrics._geo import _ordered_periods

    labels = [str(t) for t in (10, 2, 1, 12, 11, 3)]
    periods, spacing = _ordered_periods(labels)
    assert periods == ["1", "2", "3", "10", "11", "12"] and spacing == "unequal"
    assert _ordered_periods([2003, 2001, 2002]) == ([2001, 2002, 2003], "equal")
    assert _ordered_periods([2001, 2002, 2004])[1] == "unequal"
    assert _ordered_periods([1990.0, 2000.0, 1995.0]) == (
        [1990.0, 1995.0, 2000.0],
        "equal",
    )
    quarters = [pd.Period("2020Q3"), pd.Period("2020Q1"), pd.Period("2020Q2")]
    assert _ordered_periods(quarters) == (sorted(quarters), "equal")
    months = list(pd.date_range("2020-01-01", periods=4, freq="MS"))[::-1]
    assert _ordered_periods(months) == (sorted(months), "equal")
    import datetime as dt

    years = [dt.datetime(y, 1, 1) for y in (2022, 2020, 2021)]
    assert _ordered_periods(years) == (sorted(years), "equal")
    assert _ordered_periods(["b", "a", "c"]) == (["a", "b", "c"], "unknown")


def test_align_panel_long_orders_string_periods_numerically():
    gdf = _clean_lattice(3)
    w = _queen_w(gdf)
    df = _long_panel(list(gdf["unit"]), periods=(1, 2, 10))
    as_text = df.assign(year=df["year"].astype(str))
    panel, _, info = _align_panel_long(as_text, ["y"], w=w, entity="unit", time="year")
    assert info["periods"] == ["1", "2", "10"]
    assert panel["year"].tolist() == ["1"] * 9 + ["2"] * 9 + ["10"] * 9
    numeric, _, _ = _align_panel_long(df, ["y"], w=w, entity="unit", time="year")
    np.testing.assert_array_equal(panel["y"], numeric["y"])


def test_align_panel_long_time_as_value_and_bad_inputs():
    gdf = _clean_lattice(3)
    w = _queen_w(gdf)
    df = _long_panel(list(gdf["unit"]))
    panel, _, _ = _align_panel_long(df, ["y", "year"], w=w, entity="unit", time="year")
    assert list(panel.columns) == ["unit", "year", "y"]
    with pytest.raises(ValueError, match="entity column"):
        _align_panel_long(df, ["y", "unit"], w=w, entity="unit", time="year")
    with pytest.raises(ValueError, match="infinite"):
        _align_panel_long(
            df.assign(y=df["y"].where(df.index != 3, np.inf)),
            ["y"],
            w=w,
            entity="unit",
            time="year",
        )
    no_key = pd.concat([df, df.iloc[[0]].assign(unit=None)], ignore_index=True)
    with pytest.warns(GeometricsWarning, match="missing 'unit' or 'year'"):
        panel, _, _ = _align_panel_long(no_key, ["y"], w=w, entity="unit", time="year")
    assert len(panel) == len(df)


def test_align_panel_long_drops_a_period_with_no_data():
    gdf = _clean_lattice(3)
    w = _queen_w(gdf)
    df = _long_panel(list(gdf["unit"]), periods=(2001, 2002, 2003, 2004))
    df.loc[df["year"] == 2004, "y"] = np.nan  # e.g. a year not yet released
    with pytest.warns(GeometricsWarning, match="dropped 1 period"):
        _, _, info = _align_panel_long(df, ["y"], w=w, entity="unit", time="year")
    assert info["periods"] == [2001, 2002, 2003] and info["n"] == 9
    assert info["dropped"] == []


def test_align_panel_long_errors():
    gdf = _clean_lattice(3)
    w = _queen_w(gdf)
    df = _long_panel(list(gdf["unit"]))
    with pytest.raises(KeyError):
        _align_panel_long(df, ["nope"], w=w, entity="unit", time="year")
    with pytest.raises(ValueError, match="at least 4 periods"):
        _align_panel_long(df, ["y"], w=w, entity="unit", time="year", min_periods=4)
    with pytest.raises(ValueError, match="need at least 20"):
        _align_panel_long(df, ["y"], w=w, entity="unit", time="year", min_units=20)
    with pytest.raises(ValueError, match="share no ids"):
        _align_panel_long(
            df.assign(unit="q" + df["unit"]), ["y"], w=w, entity="unit", time="year"
        )
    with pytest.raises(ValueError, match="not all in the gdf"):
        _align_panel_long(df, ["y"], w=w, gdf=gdf.iloc[:5], entity="unit", time="year")
