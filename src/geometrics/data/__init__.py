"""Case-study data loaders for geometrics.

geometrics analyses take three inputs: ``gdf`` (an ID-only geometry table),
``df`` (a long panel of observations), and ``df_dict`` (a data dictionary
describing every ``df`` column). This subpackage ships two case studies in
exactly that shape — the source files are downloaded from GitHub raw URLs
pinned to a commit, verified against SHA-256 hashes, cached locally, and
reshaped:

- the **India** nighttime lights study of `quarcs-lab/project2025s-py
  <https://github.com/quarcs-lab/project2025s-py>`_, and
- the **Bolivia** PWT-anchored subnational GDP collection
  (``BOL-005popAdj-PWTscaled``, committed under ``datasets/`` in the
  geometrics repository): the 0.25-degree gridded GDP of Rossi-Hansberg &
  Zhang (2026) rescaled so national totals equal Penn World Table 11.0, at
  department (ADM1), province (ADM2), municipality (map343), and grid-cell
  level, 2012--2022.

Functions
---------
load_india
    520 Indian districts, radiance-calibrated DMSP-OLS nighttime lights panel
    (1996--2010) with 16 conditional controls.
load_india_states
    32 Indian states/union territories, corrected DMSP-OLS nighttime lights
    per capita cross-section for 1992.
load_india_raw
    The untouched source files of the district case study.
load_bolivia
    112 Bolivian provinces (ADM2), PWT-anchored GDP per capita panel
    (2012--2022).
load_bolivia343
    343 municipal-level units on a fixed 2025 geography, estimated from the grid.
load_bolivia_harmonized
    A nested ADM1, ADM2 or ADM3 panel built from the same fixed 2025 map.
load_bolivia_departments
    9 Bolivian departments (ADM1), same panel.
load_bolivia_grid
    1603 0.25-degree grid cells, same panel.
load_bolivia_raw
    The untouched files of any Bolivia level (including ADM0).
load_cigarettes
    Baltagi's US cigarette demand panel (46 states, 1963--1992) with its
    state contiguity weights (the xsmle spatial panel tutorial data).
clear_cache
    Remove the local download cache.
"""

from __future__ import annotations

import shutil
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import geopandas as gpd
import numpy as np
import pandas as pd

from geometrics.data import _registry
from geometrics.data._registry import GeometricsDataError

if TYPE_CHECKING:
    from libpysal.weights import W

__all__ = [
    "load_india",
    "load_india_states",
    "load_india_raw",
    "load_bolivia",
    "load_bolivia343",
    "load_bolivia_harmonized",
    "load_bolivia_departments",
    "load_bolivia_grid",
    "load_bolivia_raw",
    "load_cigarettes",
    "clear_cache",
    "GeometricsDataError",
]

#: Panel years available in the radiance-calibrated DMSP-OLS series.
_YEARS = (1996, 1999, 2000, 2004, 2005, 2010)

#: Paper-replication columns, carried verbatim from the source (never recomputed).
_PAPER_COLS = {
    "light96_rcr_cap": "ntl_pc_1996",
    "log_light96_rcr_cap": "log_ntl_pc_1996",
    "light_growth96_10rcr_cap": "growth_ntl_pc_9610",
}

#: Horizon (years) of the paper's growth rate ``growth_ntl_pc_9610`` (1996--2010).
_PC_HORIZON = 14

#: Population columns.
_POP_COLS = {
    "pop_96": "pop_1996",
    "pop01": "pop_2001",
}

#: The 16 conditional controls of the paper, renamed to geometrics conventions.
_CONTROL_COLS = {
    "suit_mean_snd": "agri_suitability",
    "rain_mean_snd": "rainfall",
    "mala_mean_snd": "malaria",
    "temp_mean_snd": "temperature",
    "rug_mean_snd": "ruggedness",
    "distance": "dist_coast",
    "latitude": "latitude",
    "rur_percent96_rcr": "rural_share",
    "log_tot_density_rcr": "log_pop_density",
    "sc_percent96": "sc_share",
    "st_percent96": "st_share",
    "workp_percent96": "work_share",
    "lit_percent96": "literacy_share",
    "higheredu_percent96": "higher_edu_share",
    "elechh_percent96": "electricity_share",
    "log_puccaroads": "log_paved_roads",
}

#: Column order of the district panel returned by :func:`load_india`.
_PANEL_COLUMNS = [
    "statedist",
    "state",
    "district",
    "year",
    "ntl_rural",
    "ntl_urban",
    "ntl_total",
    "ntl_pc",
    *_PAPER_COLS.values(),
    *_POP_COLS.values(),
    *_CONTROL_COLS.values(),
]

#: Column order of the states cross-section returned by :func:`load_india_states`.
_STATES_COLUMNS = ["region", "year", "ntl_sum", "pop", "ntl_pc", "log_ntl_pc"]


def _read_bundled_dict(name: str) -> pd.DataFrame:
    """Read a data dictionary CSV bundled with the package."""
    ref = resources.files("geometrics.data").joinpath(name)
    with resources.as_file(ref) as path:
        return pd.read_csv(path)


def _ensure_wgs84(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Return ``gdf`` with its CRS set to EPSG:4326 if it is missing."""
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
    return gdf


def _build_india_panel(raw: pd.DataFrame) -> pd.DataFrame:
    """Reshape the wide india520.dta table into the long geometrics panel."""
    static = raw[
        ["statedist", "state", "district", *_PAPER_COLS, *_POP_COLS, *_CONTROL_COLS]
    ].rename(columns={**_PAPER_COLS, **_POP_COLS, **_CONTROL_COLS})
    for col in ("statedist", "state", "district"):
        static[col] = static[col].astype(str)

    frames = []
    for year in _YEARS:
        frame = static.copy()
        frame["year"] = year
        frame["ntl_rural"] = raw[f"r{year}_1996_rcr_snd"].to_numpy()
        frame["ntl_urban"] = raw[f"u{year}_1996_rcr_snd"].to_numpy()
        frame["ntl_total"] = raw[f"t{year}_1996_rcr_snd"].to_numpy()
        frames.append(frame)

    df = pd.concat(frames, ignore_index=True)
    df["year"] = df["year"].astype("int64")
    # Per-capita luminosity exists only where population does: 1996 is the paper's
    # level, 2010 is rebuilt from it and the paper's annualized growth rate exactly as
    # the source paper's c02 notebook does; the other years stay missing.
    base = df["ntl_pc_1996"].to_numpy(dtype=float)
    rate = df["growth_ntl_pc_9610"].to_numpy(dtype=float)
    df["ntl_pc"] = np.where(
        df["year"] == 1996,
        base,
        np.where(df["year"] == 2010, base * np.exp(_PC_HORIZON * rate), np.nan),
    )
    df = df[_PANEL_COLUMNS]
    return df.sort_values(["statedist", "year"], ignore_index=True)


def load_india() -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the India district (n=520) nighttime lights case study.

    Downloads (or reads from the local cache) the source files of
    quarcs-lab/project2025s-py, pinned to a commit, and reshapes them into
    the three geometrics inputs.

    Returns
    -------
    gdf : geopandas.GeoDataFrame
        520 district geometries with columns ``["statedist", "geometry"]``,
        CRS EPSG:4326.
    df : pandas.DataFrame
        Long panel of 3120 rows (520 districts x 6 years: 1996, 1999, 2000,
        2004, 2005, 2010). Year-varying nighttime luminosity
        (``ntl_rural``, ``ntl_urban``, ``ntl_total``); the per-capita series
        ``ntl_pc``, observed in 1996 and 2010 only (population exists for
        1996 and 2001 alone), with the 2010 value rebuilt as
        ``ntl_pc_1996 * exp(14 * growth_ntl_pc_9610)`` exactly as the paper
        does, so ``analyze_beta_convergence(df, "ntl_pc")`` and
        ``analyze_sigma_convergence(df, "ntl_pc", method="endpoints")``
        reproduce its results; the paper-replication columns
        (``ntl_pc_1996``, ``log_ntl_pc_1996``, ``growth_ntl_pc_9610``;
        carried verbatim from the source); two population columns; and the
        16 conditional controls (repeated per year). Sorted by ``statedist``
        then ``year``.
    df_dict : pandas.DataFrame
        Data dictionary with one row per ``df`` column, in ``df`` column
        order, with columns
        ``var_name, var_def, label, type, role, can_be_na``.

    Raises
    ------
    GeometricsDataError
        If a source file cannot be downloaded or fails hash verification.

    See Also
    --------
    load_india_raw : The same source files without any reshaping.
    load_india_states : State-level (n=32) companion dataset.
    """
    gdf = gpd.read_file(_registry._fetch("india520.geojson"))
    gdf = _ensure_wgs84(gdf[["statedist", "geometry"]])
    raw = pd.read_stata(_registry._fetch("india520.dta"))
    df = _build_india_panel(raw)
    df_dict = _read_bundled_dict("india520_dict.csv")
    return gdf, df, df_dict


def load_india_states() -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the India states (n=32) nighttime lights cross-section for 1992.

    Regional sums of corrected DMSP-OLS nighttime lights (CCNL v1) over
    GlobPOP gridded population, computed in Google Earth Engine by the
    authors of quarcs-lab/project2025s-py.

    Returns
    -------
    gdf : geopandas.GeoDataFrame
        32 state/union territory geometries with columns
        ``["region", "geometry"]``, CRS EPSG:4326.
    df : pandas.DataFrame
        32 rows with columns
        ``["region", "year", "ntl_sum", "pop", "ntl_pc", "log_ntl_pc"]``
        (``year`` is always 1992).
    df_dict : pandas.DataFrame
        Data dictionary with one row per ``df`` column, in ``df`` column
        order, with columns
        ``var_name, var_def, label, type, role, can_be_na``.

    Raises
    ------
    GeometricsDataError
        If a source file cannot be downloaded or fails hash verification.

    See Also
    --------
    load_india : District-level (n=520) panel case study.
    """
    gdf = gpd.read_file(_registry._fetch("maps/india32.geojson"))
    gdf = _ensure_wgs84(gdf[["region", "geometry"]])
    df = pd.read_csv(_registry._fetch("ntl/india32_ntl_percapita_1992.csv"))
    df = df.rename(
        columns={"sum_ntl": "ntl_sum", "sum_pop": "pop", "ln_ntl_pc": "log_ntl_pc"}
    )
    df["year"] = 1992
    df = df[_STATES_COLUMNS]
    df_dict = _read_bundled_dict("india32_dict.csv")
    return gdf, df, df_dict


def load_india_raw() -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Load the untouched source files of the India district case study.

    Returns
    -------
    gdf : geopandas.GeoDataFrame
        india520.geojson with all of its properties (25 columns including
        ``geometry``), CRS EPSG:4326.
    df : pandas.DataFrame
        india520.dta read as-is: 520 rows, 341 columns.

    Raises
    ------
    GeometricsDataError
        If a source file cannot be downloaded or fails hash verification.

    See Also
    --------
    load_india : The reshaped ``(gdf, df, df_dict)`` version of this data.
    """
    gdf = _ensure_wgs84(gpd.read_file(_registry._fetch("india520.geojson")))
    df = pd.read_stata(_registry._fetch("india520.dta"))
    return gdf, df


# ---------------------------------------------------------------------------
# Bolivia — BOL-005popAdj-PWTscaled (PWT-anchored subnational GDP, 2012-2022)
# ---------------------------------------------------------------------------

#: Registry file stems per Bolivia level: (directory, file stem).
_BOL_LEVELS = {
    "adm0": ("ADM0", "bolivia_adm0"),
    "adm1": ("ADM1", "bolivia_adm1"),
    "adm2": ("ADM2", "bolivia_adm2"),
    "grid": ("GRID", "bolivia_grid_cells"),
}

_BOL_CITATION = """    The product is derived data; cite the underlying GDP estimates, the
    national benchmark, and the boundaries:

    - Rossi-Hansberg, E., & Zhang, J. (2026). Local GDP estimates around the
      world. *Journal of Urban Economics*, 154, 103871.
    - Feenstra, R. C., Inklaar, R., & Timmer, M. P. (2015). The Next
      Generation of the Penn World Table. *American Economic Review*,
      105(10), 3150-3182. Data: Penn World Table 11.0.
    - GADM (2022). Database of Global Administrative Areas, version 4.10.

    Full methodological documentation (the proportional rescaling to PWT
    national totals, the 0_05 low-density censoring, and per-level
    dictionaries) lives in ``datasets/BOL-005popAdj-PWTscaled/README.md`` of
    the geometrics repository."""


def _normalize_bolivia_dict(
    df_dict: pd.DataFrame, entity: str, demote: tuple[str, ...]
) -> pd.DataFrame:
    """Return the shipped dictionary with exactly one entity-typed row.

    The source dictionaries mark compound keys (e.g. ``gid`` + ``iso``) as
    ``type="entity"``. Within this single-country collection the ``entity``
    column alone is unique, so every other key component in ``demote`` is
    retyped ``factor`` with a provenance note appended to its definition.
    """
    out = df_dict.copy()
    for name in demote:
        row = out["var_name"] == name
        out.loc[row, "type"] = "factor"
        out.loc[row, "var_def"] = (
            out.loc[row, "var_def"].astype(str)
            + f" In this single-country collection the entity id is {entity!r};"
            " this column is kept as a factor."
        )
    return out


def _load_bolivia_level(
    level: str, entity: str
) -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame]:
    """Load one admin level of the Bolivia collection as the geometrics trio."""
    folder, stem = _BOL_LEVELS[level]
    gdf = gpd.read_file(_registry._fetch_bolivia(f"{folder}/{stem}_boundaries.gpkg"))
    gdf = _ensure_wgs84(gdf[[entity, "geometry"]])
    df = pd.read_csv(_registry._fetch_bolivia(f"{folder}/{stem}.csv"))
    df["year"] = df["year"].astype("int64")
    df = df.sort_values([entity, "year"], ignore_index=True)
    df_dict = pd.read_csv(_registry._fetch_bolivia(f"{folder}/{stem}_data_def.csv"))
    df_dict = _normalize_bolivia_dict(df_dict, entity, demote=("iso",))
    return gdf, df, df_dict


def load_bolivia() -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the Bolivia province (ADM2, n=112) PWT-anchored GDP panel.

    Subnational GDP for 2012--2022 derived from the 0.25-degree gridded
    estimates of Rossi-Hansberg & Zhang (2026) under their most aggressive
    low-population-density censoring (``0_05``), proportionally rescaled so
    Bolivian national totals equal Penn World Table 11.0 (``rgdpo`` and
    ``pop``), and aggregated to GADM 4.10 provinces. GDP and population are
    therefore in interpretable 2021 PPP US$ units and the relative spatial
    pattern of the underlying model is preserved exactly.

    {citation}

    Returns
    -------
    gdf : geopandas.GeoDataFrame
        112 province geometries with columns ``["gid", "geometry"]``, CRS
        EPSG:4326. Five provinces (``BOL.2.1_2``, ``BOL.2.8_2``,
        ``BOL.2.11_2``, ``BOL.2.13_2``, ``BOL.5.16_2``) have **no panel
        rows** because the grid centroid method assigned no cells to them.
        This is not an observed GDP zero.
        geometrics' alignment warns about them, which is expected.
    df : pandas.DataFrame
        Balanced panel of 1177 rows (107 provinces x 11 years, 2012--2022).
        Key variables: ``gdp_pwt`` (millions of 2021 PPP US$), ``pop_pwt``
        (millions of persons), ``gdppc`` (2021 PPP US$ per person) and
        ``ln_gdppc``, plus provenance/scaling columns documented in the
        dictionary. Sorted by ``gid`` then ``year``.
    df_dict : pandas.DataFrame
        Data dictionary with one row per ``df`` column, in ``df`` column
        order (``gid`` is the entity, ``name`` the entity name, ``year`` the
        time id).

    Raises
    ------
    GeometricsDataError
        If a source file cannot be downloaded or fails hash verification.

    See Also
    --------
    load_bolivia_departments : Department-level (ADM1, n=9) version.
    load_bolivia_grid : The underlying 0.25-degree grid cells (n=1603).
    load_bolivia_raw : Untouched files of any level, including ADM0.
    """
    return _load_bolivia_level("adm2", "gid")


def load_bolivia_departments() -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the Bolivia department (ADM1, n=9) PWT-anchored GDP panel.

    The department-level aggregation of the same product as
    :func:`load_bolivia`: Rossi-Hansberg & Zhang (2026) gridded GDP under
    0_05 censoring, rescaled to Penn World Table 11.0 national totals, on
    GADM 4.10 boundaries, 2012--2022, in 2021 PPP US$.

    {citation}

    Returns
    -------
    gdf : geopandas.GeoDataFrame
        9 department geometries with columns ``["gid", "geometry"]``, CRS
        EPSG:4326.
    df : pandas.DataFrame
        Balanced panel of 99 rows (9 departments x 11 years). Key variables
        as in :func:`load_bolivia`.
    df_dict : pandas.DataFrame
        Data dictionary with one row per ``df`` column, in ``df`` column
        order.

    Raises
    ------
    GeometricsDataError
        If a source file cannot be downloaded or fails hash verification.

    See Also
    --------
    load_bolivia : Province-level (ADM2, n=112) version.
    load_bolivia_grid : The underlying 0.25-degree grid cells (n=1603).
    """
    return _load_bolivia_level("adm1", "gid")


def load_bolivia_grid() -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the Bolivia 0.25-degree grid cells (n=1603) PWT-anchored GDP panel.

    The raw cells of the same product as :func:`load_bolivia` before any
    administrative aggregation: Rossi-Hansberg & Zhang (2026) gridded GDP
    under 0_05 censoring, rescaled to Penn World Table 11.0 national totals,
    2012--2022, in 2021 PPP US$.

    The source keys cells by the compound (``cell_id``, ``subcell_id``,
    ``subcell_id_0_25``); geometrics needs a single entity id shared between
    ``gdf`` and ``df``, so the loader synthesizes ``cell`` as
    ``cell_id.subcell_id.subcell_id_0_25`` and joins the geometry on the
    cells' unique (longitude, latitude) southwest corners.

    {citation}

    Returns
    -------
    gdf : geopandas.GeoDataFrame
        1603 grid-cell polygons with columns ``["cell", "geometry"]``, CRS
        EPSG:4326.
    df : pandas.DataFrame
        Balanced panel of 17633 rows (1603 cells x 11 years) with ``cell``
        first, then every source column. Sorted by ``cell`` then ``year``.
    df_dict : pandas.DataFrame
        Data dictionary with one row per ``df`` column, in ``df`` column
        order (``cell`` is the sole entity-typed row; the three source key
        components are kept as factors).

    Raises
    ------
    GeometricsDataError
        If a source file cannot be downloaded or fails hash verification.

    See Also
    --------
    load_bolivia : Province-level (ADM2, n=112) aggregation.
    load_bolivia_departments : Department-level (ADM1, n=9) aggregation.
    """
    folder, stem = _BOL_LEVELS["grid"]
    df = pd.read_csv(_registry._fetch_bolivia(f"{folder}/{stem}.csv"))
    df["year"] = df["year"].astype("int64")
    cell = (
        df["cell_id"].astype(str)
        + "."
        + df["subcell_id"].astype(str)
        + "."
        + df["subcell_id_0_25"].astype(str)
    )
    df.insert(0, "cell", cell)
    df = df.sort_values(["cell", "year"], ignore_index=True)

    # Read the legacy file for its matching roster, not its centered boxes.
    from geometrics.data._bolivia343 import canonical_grid_footprints

    gdf = gpd.read_file(_registry._fetch_bolivia(f"{folder}/{stem}.gpkg"))
    lookup = df[["cell", "longitude", "latitude"]].drop_duplicates()
    gdf = _ensure_wgs84(
        gdf.merge(lookup, on=["longitude", "latitude"], validate="1:1")[
            ["cell", "geometry"]
        ]
    )

    df_dict = pd.read_csv(_registry._fetch_bolivia(f"{folder}/{stem}_data_def.csv"))
    df_dict = _normalize_bolivia_dict(
        df_dict, "cell", demote=("cell_id", "subcell_id", "subcell_id_0_25")
    )
    for col in ("longitude", "latitude"):
        field = df_dict["var_name"].eq(col)
        df_dict.loc[field, "var_def"] = (
            f"Source {col} of the southwest corner of the full 0.25-degree cell "
            "(degrees, EPSG:4326), not its centroid."
        )
        df_dict.loc[field, "label"] = f"Southwest-corner {col}"
    legacy = df_dict["var_name"].isin(
        [
            "gid_1",
            "name_1",
            "engtype_1",
            "adm1_assign",
            "gid_2",
            "name_2",
            "engtype_2",
            "adm2_assign",
        ]
    )
    df_dict.loc[legacy, "var_def"] += (
        " Historical GADM assignment based on the legacy centered geometry; "
        "do not use as a parent key for the corrected grid."
    )
    gdf = canonical_grid_footprints(gdf, df)

    cell_row = pd.DataFrame(
        [
            {
                "var_name": "cell",
                "var_def": (
                    "Single cell id synthesized by geometrics as "
                    "cell_id.subcell_id.subcell_id_0_25 (the source's compound "
                    "key); unique per 0.25-degree cell."
                ),
                "label": "Grid cell",
                "type": "entity",
                "role": "",
                "can_be_na": False,
            }
        ]
    )
    df_dict = pd.concat([cell_row, df_dict], ignore_index=True)
    return gdf, df, df_dict


def load_bolivia343() -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame]:
    """Load estimated GDP for Bolivia's 343 municipal-level units.

    Builds the panel from the pinned PWT 11.0-anchored quarter-degree GDP
    and population grid, not the province aggregates. Cell totals are
    apportioned by overlap with SDSN Bolivia's fixed 2025 municipal
    geography (map343). This includes Indigenous autonomies and applies
    the same boundaries retrospectively to 2012--2022. The inputs are
    checksum-verified and cached. The estimates are constructed at load
    time, not downloaded municipal accounts.

    GDP uses fixed within-cell area weights. A source cell without a
    municipal overlap is not allocated. The default GDP per capita uses the
    annual INE population projections, harmonized to map343. For 333 units
    the projection is matched one to one; for 10 linked units the combined
    historical projections are split using interpolated 2012 and 2024 census
    shares. These 10 estimates are not direct INE projections. The area-
    allocated source population and its GDP-per-capita ratio remain available.
    See the Bolivia municipal GDP construction article and notebook for
    coverage, sensitivity checks and limits on interpretation.

    Returns
    -------
    gdf : geopandas.GeoDataFrame
        343 municipal-level geometries with columns 'geo_id' and 'geometry',
        CRS EPSG:4326.
    df : pandas.DataFrame
        Long panel of 3773 rows (343 units x 11 years). Key columns are
        'geo_id', 'name', 'year', 'gdp_pwt' (millions of 2021 PPP US$),
        'pop_ine' (persons), 'gdppc' (2021 PPP US$ per person), and
        'ln_gdppc'. 'pop_ine_method' and 'pop_ine_group' document projection
        support. A separate 'pop_census_2012' and 'gdppc_census_2012' are
        available only for 2012. 'pop_pwt' (millions of people), 'gdppc_pwt'
        and 'ln_gdppc_pwt' retain the original modeled-population comparison.
        Rows with no source GDP coverage retain their population and keys.
    df_dict : pandas.DataFrame
        Dictionary in panel-column order. 'geo_id' is the entity identifier
        and 'year' the time identifier.

    Raises
    ------
    GeometricsDataError
        If a source file cannot be retrieved or fails its checksum.

    See Also
    --------
    load_bolivia_grid : The pinned source grid and source-data dictionary.
    load_bolivia : Original GADM provinces, constructed by centroid assignment.
    """
    from geometrics.data._bolivia343 import build_bolivia343

    grid, panel, _ = load_bolivia_grid()
    municipalities = gpd.read_file(_registry._fetch_bolivia343_map())
    result = build_bolivia343(grid, panel, municipalities)
    panel, dictionary = _with_bolivia343_population(result.panel)
    return result.gdf, panel, dictionary


def _with_bolivia343_population(
    panel: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach INE denominators and publish ratios in dictionary order."""
    from geometrics.data._bolivia_population import attach_bolivia343_population

    panel = attach_bolivia343_population(panel).rename(
        columns={
            "pop_ine_harmonized": "pop_ine",
            "pop_ine_census2012": "pop_census_2012",
            "gdppc": "gdppc_pwt",
            "ln_gdppc": "ln_gdppc_pwt",
        }
    )
    gdp_dollars = panel["gdp_pwt"] * 1_000_000
    panel["gdppc"] = gdp_dollars / panel["pop_ine"].where(panel["pop_ine"].gt(0))
    panel["ln_gdppc"] = np.log(panel["gdppc"].where(panel["gdppc"].gt(0)))
    census = panel["pop_census_2012"].astype(float)
    panel["gdppc_census_2012"] = gdp_dollars / census.where(census.gt(0))
    dictionary = _read_bundled_dict("bolivia343_dict.csv")
    return panel[dictionary["var_name"].tolist()], dictionary


def load_bolivia_harmonized(
    level: Literal["adm1", "adm2", "adm3"] = "adm3",
) -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the nested Bolivia 2025 geography at one of three scales.

    Municipal estimates are built by :func:`load_bolivia343`. Departments
    and provinces union those same polygons and add their GDP and
    population using the pinned GeoDevelopment Observatory hierarchy.
    GDP per capita is derived after summing GDP and harmonized INE persons;
    the PWT-population comparison is returned separately. Unassigned GRID
    mass stays outside all three scales. This is a separate geography and allocation
    from :func:`load_bolivia` and :func:`load_bolivia_departments`.

    Parameters
    ----------
    level : {"adm1", "adm2", "adm3"}
        9 departments, 113 provinces, or 343 municipal-level units,
        respectively. All use fixed 2025 geography for 2012--2022.

    Returns
    -------
    gdf : geopandas.GeoDataFrame
        Geometry keyed by Observatory geo_id in EPSG:4326.
    df : pandas.DataFrame
        Long modeled GDP and population panel. The two coarser scales
        include counts of child units, children with modeled totals and
        children with interpolated population shares.
    df_dict : pandas.DataFrame
        Data dictionary in panel column order.
    """
    if level not in {"adm1", "adm2", "adm3"}:
        raise ValueError("level must be 'adm1', 'adm2' or 'adm3'")
    gdf, panel, dictionary = load_bolivia343()
    if level == "adm3":
        return gdf, panel, dictionary

    from geometrics.data._bolivia_harmonized import rollup_map343

    units = pd.read_csv(_registry._fetch_bolivia343_units())
    gdf, panel = rollup_map343(gdf, panel, units, level)
    return gdf, panel, _read_bundled_dict("bolivia_harmonized_dict.csv")


def load_bolivia_raw(
    level: Literal["adm0", "adm1", "adm2", "grid"] = "adm2",
) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Load the untouched files of one Bolivia level (including ADM0).

    Parameters
    ----------
    level : {"adm0", "adm1", "adm2", "grid"}
        Which level of the collection to load. ``"adm0"`` is the national
        aggregate (one unit; useful for checking the PWT anchoring).

    Returns
    -------
    df : pandas.DataFrame
        The level's long panel CSV read as-is.
    gdf : geopandas.GeoDataFrame
        The level's geometry with all of its attribute columns (the
        boundaries GeoPackage for admin levels; the cells GeoPackage for
        ``"grid"``), CRS EPSG:4326.

    Raises
    ------
    GeometricsDataError
        If a source file cannot be downloaded or fails hash verification.

    See Also
    --------
    load_bolivia : The reshaped ``(gdf, df, df_dict)`` province version.
    """
    if level not in _BOL_LEVELS:
        raise ValueError(
            f"load_bolivia_raw: unknown level {level!r} — expected one of "
            f"{sorted(_BOL_LEVELS)}"
        )
    folder, stem = _BOL_LEVELS[level]
    df = pd.read_csv(_registry._fetch_bolivia(f"{folder}/{stem}.csv"))
    geo_name = (
        f"{folder}/{stem}.gpkg"
        if level == "grid"
        else (f"{folder}/{stem}_boundaries.gpkg")
    )
    gdf = _ensure_wgs84(gpd.read_file(_registry._fetch_bolivia(geo_name)))
    return df, gdf


for _fn in (load_bolivia, load_bolivia_departments, load_bolivia_grid):
    # The placeholder sits at the docstring's 4-space body indent; the citation
    # block carries its own indentation, so the indent is consumed with it.
    _fn.__doc__ = (_fn.__doc__ or "").replace("    {citation}", _BOL_CITATION)
del _fn


# ---------------------------------------------------------------------------
# Baltagi's cigarette demand panel (spatial panel case study)
# ---------------------------------------------------------------------------

#: State codes 1-46 of baltagi_cigar.dta in order: the 48 contiguous states plus DC,
#: alphabetical by name, without Colorado, North Carolina and Oregon. The order is
#: pinned by the contiguity of Wct_bin.dta (tests/test_data_cigarettes.py).
_CIG_STATES = (
    ("AL", "Alabama"),
    ("AZ", "Arizona"),
    ("AR", "Arkansas"),
    ("CA", "California"),
    ("CT", "Connecticut"),
    ("DE", "Delaware"),
    ("DC", "District of Columbia"),
    ("FL", "Florida"),
    ("GA", "Georgia"),
    ("ID", "Idaho"),
    ("IL", "Illinois"),
    ("IN", "Indiana"),
    ("IA", "Iowa"),
    ("KS", "Kansas"),
    ("KY", "Kentucky"),
    ("LA", "Louisiana"),
    ("ME", "Maine"),
    ("MD", "Maryland"),
    ("MA", "Massachusetts"),
    ("MI", "Michigan"),
    ("MN", "Minnesota"),
    ("MS", "Mississippi"),
    ("MO", "Missouri"),
    ("MT", "Montana"),
    ("NE", "Nebraska"),
    ("NV", "Nevada"),
    ("NH", "New Hampshire"),
    ("NJ", "New Jersey"),
    ("NM", "New Mexico"),
    ("NY", "New York"),
    ("ND", "North Dakota"),
    ("OH", "Ohio"),
    ("OK", "Oklahoma"),
    ("PA", "Pennsylvania"),
    ("RI", "Rhode Island"),
    ("SC", "South Carolina"),
    ("SD", "South Dakota"),
    ("TN", "Tennessee"),
    ("TX", "Texas"),
    ("UT", "Utah"),
    ("VT", "Vermont"),
    ("VA", "Virginia"),
    ("WA", "Washington"),
    ("WV", "West Virginia"),
    ("WI", "Wisconsin"),
    ("WY", "Wyoming"),
)

#: Column order of the panel returned by :func:`load_cigarettes`.
_CIG_COLUMNS = [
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


def load_cigarettes() -> tuple[W, pd.DataFrame, pd.DataFrame]:
    """Load Baltagi's US cigarette demand panel with its contiguity weights.

    The panel of Baltagi & Levin (1992) used in Stata's ``xsmle`` spatial panel
    tutorials: real per-capita cigarette sales, prices and income for 46 US
    states over 1963-1992 (1,380 state-years, balanced). The files come from
    ``quarcs-lab/data-open`` (``cigar/baltagi_cigar.dta`` and the binary
    first-order contiguity matrix ``cigar/Wct_bin.dta``) pinned to a commit and
    verified against SHA-256 hashes.

    There is no geometry: the spatial structure ships as the weights object, so
    pass ``w=`` (and no ``gdf``) to :func:`geometrics.analyze_spatial_panel_model`.

    Returns
    -------
    w : libpysal.weights.W
        Row-standardized state contiguity weights (46 units, ids = ``state``
        postal codes in Baltagi's state-code order), with ``geometrics_meta``.
    df : pandas.DataFrame
        1,380 rows with columns ``["state", "state_name", "state_code", "year",
        "logc", "logp", "logpn", "logy", "pop", "pop16"]``, sorted by state and
        year. Declare labels, roles and panel ids with
        ``set_labels(df, df_dict, set_panel=True)`` (outcome ``logc``;
        covariates ``logp`` and ``logy``).
    df_dict : pandas.DataFrame
        Data dictionary with one row per ``df`` column, in ``df`` column order,
        with columns ``var_name, var_def, label, type, role, can_be_na``.

    Raises
    ------
    GeometricsDataError
        If a source file cannot be downloaded or fails hash verification.

    Notes
    -----
    Cite Baltagi, B. H., & Levin, D. (1992). Cigarette taxation: raising
    revenues and reducing consumption. *Structural Change and Economic
    Dynamics*, 3(2), 321-335; and Baltagi, B. H. (2021). *Econometric Analysis
    of Panel Data* (6th ed.), Springer, which distributes the data.
    """
    from libpysal.weights import full2W

    raw = pd.read_stata(_registry._fetch_cigarettes("baltagi_cigar.dta"))
    wmat = pd.read_stata(_registry._fetch_cigarettes("Wct_bin.dta")).to_numpy(
        dtype=float
    )
    codes = {i + 1: abbr for i, (abbr, _) in enumerate(_CIG_STATES)}
    names = dict(_CIG_STATES)

    df = pd.DataFrame(
        {
            "state": raw["state"].astype(int).map(codes),
            "state_code": raw["state"].astype(int),
            "year": raw["year"].astype(int) + 1963,
            **{
                c: raw[c].astype(float)
                for c in ["logc", "logp", "logpn", "logy", "pop", "pop16"]
            },
        }
    )
    df["state_name"] = df["state"].map(names)
    df = df[_CIG_COLUMNS].sort_values(["state_code", "year"]).reset_index(drop=True)

    ids = [abbr for abbr, _ in _CIG_STATES]
    w = full2W(wmat, ids=ids)
    w.transform = "r"
    w.geometrics_meta = {
        "method": "contiguity (Wct_bin)",
        "k": None,
        "threshold": None,
        "power": None,
        "crs": None,
        "islands_attached": False,
        "row_standardized": True,
        "n": w.n,
        "spec": "state contiguity (Wct_bin, row-standardized), n=46",
    }
    df_dict = _read_bundled_dict("cigarettes_dict.csv")
    return w, df, df_dict


def clear_cache() -> None:
    """Remove the local cache of downloaded case-study files.

    Deletes the pooch cache directory used by the loaders (the OS cache
    directory for ``geometrics``, or the directory named by the
    ``GEOMETRICS_DATA_DIR`` environment variable). The next loader call
    downloads the files again.
    """
    cache_dir = Path(_registry._POOCH.abspath)
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
