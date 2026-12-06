"""Tests for :func:`geometrics.data.load_cigarettes`.

Offline tests serve the loader from small ``.dta`` stand-ins written from the xsmle
parity fixtures (the panel and the contiguity edge list Stata exported from the same
pinned files), through the ``_fetch_cigarettes`` seam. ``logpn``, ``pop`` and
``pop16`` are not in those fixtures, so the stand-in fills them with placeholders.
The ``network`` tests exercise the real pinned, hash-verified download.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from _xsmle_reference import FIXTURES, estimates, impacts
from geometrics.data import load_cigarettes

COLUMNS = [
    "state",
    "state_name",
    "state_code",
    "year",
    "logc",
    "logp",
    "logpn",
    "logy",
    "pop",
    "pop16",
]


@pytest.fixture(autouse=True)
def _offline_fetch(request, monkeypatch, tmp_path_factory):
    """Write ``.dta`` stand-ins from the committed fixtures and serve them."""
    if "network" in request.keywords:
        return
    from geometrics.data import _registry

    folder = tmp_path_factory.mktemp("cigar")
    panel = pd.read_csv(FIXTURES / "cig_data.csv")
    raw = pd.DataFrame(
        {
            "state": panel["state"].astype("int8"),
            "year": panel["year"].astype("int8"),
            "logc": panel["logc"],
            "logp": panel["logp"],
            "logpn": panel["logp"] - 0.1,
            "logy": panel["logy"],
            "pop": 1000.0,
            "pop16": 700.0,
        }
    )
    raw.to_stata(folder / "baltagi_cigar.dta", write_index=False)
    edges = pd.read_csv(FIXTURES / "cig_W_binary.csv")
    dense = np.zeros((46, 46), dtype="float32")
    dense[edges["row_id"] - 1, edges["col_id"] - 1] = edges["weight"]
    pd.DataFrame(dense, columns=[f"m{i}" for i in range(1, 47)]).to_stata(
        folder / "Wct_bin.dta", write_index=False
    )

    def fake_fetch(name: str) -> Path:
        path = folder / name
        assert path.exists(), f"stand-in missing: {path}"
        return path

    monkeypatch.setattr(_registry, "_fetch_cigarettes", fake_fetch)


def test_shapes_columns_and_order():
    w, df, _ = load_cigarettes()
    assert w.n == 46
    assert list(df.columns) == COLUMNS
    assert df.shape == (1380, 10)
    assert (df.groupby("state")["year"].count() == 30).all()
    assert df["year"].min() == 1963 and df["year"].max() == 1992
    assert df["state_code"].is_monotonic_increasing
    assert df.loc[0, "state"] == "AL" and df.loc[0, "state_name"] == "Alabama"
    assert df.loc[0, "logc"] == pytest.approx(4.54223038621422)


def test_weights_pin_the_state_code_mapping():
    """Baltagi codes 1-46 = 48 contiguous states + DC, alphabetical, minus CO, NC, OR."""
    w, df, _ = load_cigarettes()
    assert list(w.id_order) == list(dict.fromkeys(df["state"]))
    assert not {"CO", "NC", "OR"} & set(w.id_order)
    expected = {
        "AL": {"FL", "GA", "MS", "TN"},
        "CA": {"AZ", "NV"},
        "DC": {"MD", "VA"},
        "WA": {"ID"},
        "NV": {"AZ", "CA", "ID", "UT"},
    }
    for state, nbrs in expected.items():
        assert set(w.neighbors[state]) == nbrs
    full, _ = w.full()
    np.testing.assert_allclose(full.sum(axis=1), 1.0)
    assert w.geometrics_meta["spec"].startswith("state contiguity")


def test_dictionary_contract():
    _, df, df_dict = load_cigarettes()
    assert list(df_dict.columns) == [
        "var_name",
        "var_def",
        "label",
        "type",
        "role",
        "can_be_na",
    ]
    assert list(df_dict["var_name"]) == list(df.columns)
    roles = dict(zip(df_dict["var_name"], df_dict["role"].fillna(""), strict=True))
    assert roles["logc"] == "outcome"
    assert {k for k, v in roles.items() if v == "covariate"} == {"logp", "logy"}
    types = dict(zip(df_dict["var_name"], df_dict["type"], strict=True))
    assert types["state"] == "entity" and types["year"] == "time"


def test_end_to_end_matches_xsmle_through_the_public_api():
    """Declared roles + weights alone reproduce ``xsmle logc logp logy, fe model(sdm)``."""
    from geometrics import set_labels
    from geometrics.spatial_panel import analyze_spatial_panel_model

    w, df, df_dict = load_cigarettes()
    df = set_labels(df, df_dict, set_panel=True)
    res = analyze_spatial_panel_model(df, w=w, fe_type="ind", impacts_vcov="dm")
    target = estimates("cig_sdm_ind")
    np.testing.assert_allclose(res.df["estimate"], target["b"], rtol=2e-6, atol=1e-9)
    np.testing.assert_allclose(res.df["se"], target["se"], rtol=2e-6)
    lr = impacts("cig_sdm_ind")
    total = lr[lr["eq"] == "LR_Total"]["b"].to_numpy()
    np.testing.assert_allclose(res.impacts["total"], total, rtol=2e-6)
    assert res.fig_map is None


@pytest.mark.network
def test_network_download_matches_the_fixtures():
    w, df, _ = load_cigarettes()
    panel = pd.read_csv(FIXTURES / "cig_data.csv")
    panel = panel.sort_values(["state", "year"]).reset_index(drop=True)
    np.testing.assert_allclose(df["logc"], panel["logc"], rtol=1e-12)
    np.testing.assert_allclose(df["logy"], panel["logy"], rtol=1e-12)
    assert set(w.neighbors["AL"]) == {"FL", "GA", "MS", "TN"}
    assert df["pop"].gt(0).all()
