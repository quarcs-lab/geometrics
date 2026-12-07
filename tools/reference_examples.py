"""Curated, self-contained examples for the API reference notebooks."""

from dataclasses import dataclass
from textwrap import dedent


@dataclass(frozen=True)
class Example:
    note: str
    setup: str
    run: str
    extra: str = ""


INDIA = """\
gdf, df, dictionary = gm.data.load_india()
df = gm.set_labels(df, dictionary, set_panel=True)
display(df[["statedist", "year", "ntl_total"]].head())
"""
INDIA_W = INDIA + 'w = gm.make_weights(gdf, method="knn", k=6)\n'
#: The data of Mendez, Kabiraj & Li (2026): per-capita lights in 1996 and 2010 and the
#: paper's spatial weights, six nearest neighbors on WGS84 district centroids.
INDIA_PAPER = """\
gdf, df, dictionary = gm.data.load_india()
df = gm.set_labels(df, dictionary, set_panel=True)
w = gm.make_weights(gdf, method="knn", k=6, crs=None)
display(df.loc[df["year"].isin([1996, 2010]), ["statedist", "district", "year", "ntl_pc"]].head())
"""
#: Models 1-4 of the paper's Table 2: controls and state fixed effects on or off.
INDIA_MODELS = (
    INDIA_PAPER
    + """\
# The paper's 16 geographic and socioeconomic controls (the initial level is the regressor).
controls = [
    v for v in dictionary.loc[dictionary["role"] == "covariate", "var_name"]
    if v != "log_ntl_pc_1996"
]
specs = {
    "Model 1": (None, None),
    "Model 2": (None, "state"),
    "Model 3": (controls, None),
    "Model 4": (controls, "state"),
}
"""
)
BOLIVIA = """\
gdf, df, dictionary = gm.data.load_bolivia()
df = gm.set_labels(df, dictionary, set_panel=True)
gdf = gdf.loc[gdf["gid"].isin(df["gid"])].copy()
display(df[["gid", "year", "gdppc"]].head())
"""
BOLIVIA_CS = (
    BOLIVIA
    + """\
import numpy as np

cs = gm.growth_cross_section(df, "gdppc")
cs["ln_initial"] = np.log(cs["initial"])
cs["year"] = 2012
cs = gm.set_panel(cs, entity="gid", time="year")
gdf = gdf.loc[gdf["gid"].isin(cs["gid"])].copy()
"""
)
CIGARETTES = """\
w, df, dictionary = gm.data.load_cigarettes()
df = gm.set_labels(df, dictionary, set_panel=True)
display(df[["state", "year", "logc", "logp", "logy"]].head())
"""
LOCAL = """\
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

# A small reproducible lattice with a predictor whose slope increases eastward.
row, col = np.indices((8, 8)).reshape(2, -1)
ids = [f"cell-{r}-{c}" for r, c in zip(row, col)]
gdf = gpd.GeoDataFrame(
    {"unit": ids},
    geometry=[box(c * 1000, r * 1000, (c + 1) * 1000, (r + 1) * 1000)
              for r, c in zip(row, col)],
    crs="EPSG:3857",
)
rng = np.random.default_rng(20260702)
x = rng.normal(size=len(ids))
df = pd.DataFrame({
    "unit": ids, "year": 2020, "x": x,
    "y": 0.5 + (1 + col / 7) * x + rng.normal(0, 0.1, len(ids)),
})
df = gm.set_panel(df, entity="unit", time="year")
display(df.head())
"""


#: Every result reads itself in plain language; the reading follows the output.
READING = "display(Markdown(result.interpret()))"
#: Recipes whose figure has two panels side by side: the docs give it a 760 px floor
#: (scrolled sideways on a phone) so the panels stay readable.
WIDE = {
    "explore_lisa_cluster_map",
    "analyze_sigma_convergence",
    "compare_beta_convergence",
}


def result(
    note: str,
    setup: str,
    call: str,
    output: str = "display(result.fig)",
    extra: str = "",
) -> Example:
    if "interpret()" not in output:
        output = f"{output}\n{READING}"
    return Example(note, setup, f"result = {call}\n{output}", extra)


EXAMPLES = {
    "explore_choropleth_map": result(
        "Map total nighttime lights in 2010 across Indian districts. Quantile colors show relative position, not equally spaced changes in radiance.",
        INDIA,
        'gm.explore_choropleth_map(df, "ntl_total", gdf=gdf, period=2010, tiles=None)',
    ),
    "explore_connectivity_map": result(
        "Display the six-nearest-neighbor graph for Indian districts. A visible link is a modeling choice, not a measured flow.",
        INDIA_W,
        "gm.explore_connectivity_map(gdf, w=w)",
    ),
    "explore_moran_plot": result(
        "Compare each district's initial log lights per person to its spatial lag. Moran's I is a measure of association, not a spillover effect.",
        INDIA_W,
        """gm.explore_moran_plot(
    df, "log_ntl_pc_1996", gdf=gdf, w=w, period=1996, permutations=99
)""",
        "display(result.fig)\n" + READING,
    ),
    "explore_lisa_cluster_map": result(
        'Map local clusters of initial log lights per person beside the Moran scatterplot; one legend shows or hides a cluster type in both panels. adjust="fdr" controls the false-discovery rate across all districts. Treat local significance as exploratory; change the weights or the correction to check sensitivity.',
        INDIA_W,
        """gm.explore_lisa_cluster_map(
    df, "log_ntl_pc_1996", gdf=gdf, w=w, period=1996, adjust="fdr",
)""",
        "display(result.fig)\n" + READING,
    ),
    "explore_moran_over_time": result(
        "Track spatial association in total lights across actual observation years. Use fixed district IDs and one graph to make the values comparable.",
        INDIA_W,
        'gm.explore_moran_over_time(df, "ntl_total", gdf=gdf, w=w, permutations=99)',
        "display(result.df)\ndisplay(result.fig)",
    ),
    "explore_distribution_over_time": result(
        "Compare the distribution of estimated provincial GDP per person over time. Changes in the distribution do not reveal which particular province moved.",
        BOLIVIA,
        'gm.explore_distribution_over_time(df, "gdppc")',
    ),
    "explore_spacetime_heatmap": result(
        "Keep each Bolivian province in the same heatmap row across years. Log GDP per person compresses the right tail.",
        BOLIVIA,
        'gm.explore_spacetime_heatmap(df, "ln_gdppc", gdf=gdf, sort_by="north_south")',
    ),
    "analyze_beta_convergence": Example(
        "Reproduce Model 1 of Mendez, Kabiraj & Li (2026): growth of nighttime lights per person between 1996 and 2010 on its initial level, in OLS and a spatial Durbin model on the paper's six-nearest-neighbor weights. The scatter is the paper's Fig. 2, with its outlying districts named; direct and indirect estimates are associations, not identified causal spillovers.",
        INDIA_PAPER,
        """ols = gm.analyze_beta_convergence(
    df, "ntl_pc", label=["Bharuch", "Chamoli", "Rudraprayag"]
)
sdm = gm.analyze_beta_convergence(df, "ntl_pc", model="sdm", gdf=gdf, w=w)
print(f"OLS slope: {ols.beta_total:.3f}; speed {ols.speed:.1%} a year; "
      f"half-life {ols.half_life:.0f} years")
print(f"SDM direct / indirect / total: {sdm.beta_direct:.3f} / "
      f"{sdm.beta_indirect:.3f} / {sdm.beta_total:.3f}")
display(ols.fig)
display(Markdown(sdm.interpret()))""",
    ),
    "analyze_sigma_convergence": result(
        "Compare the spread of log nighttime lights per person across Indian districts in 1996 and 2010, the paper's sigma-convergence result. The series has two observation years, so the endpoints mode compares them directly; with three or more years the default mode fits a dispersion trend instead.",
        INDIA_PAPER,
        'gm.analyze_sigma_convergence(df, "ntl_pc", method="endpoints")',
        "display(result.gt)\ndisplay(result.fig)",
    ),
    "compare_beta_convergence": result(
        "Fit the paper's four specifications as spatial Durbin models and stack them into its Tables 2 and 3: OLS beside the SDM's direct, indirect and total associations, with the implied speeds and half-lives. The figure draws 90% intervals (alpha=0.10), the 10% level at which the paper reads its spillovers.",
        INDIA_MODELS,
        """gm.compare_beta_convergence(
    {
        name: gm.analyze_beta_convergence(
            df, "ntl_pc", x, model="sdm", gdf=gdf, w=w, fixed_effects=fe
        )
        for name, (x, fe) in specs.items()
    },
    alpha=0.10,  # 90% intervals: spillovers significant at the 10% level clear zero
)""",
        "display(result.gt)\ndisplay(result.fig)",
    ),
    "analyze_convergence_clubs": result(
        "Use Phillips-Sul log(t) tests to look for groups with shared paths in Bolivia. Clubs are data-driven; check sensitivity to the sample and series definition.",
        BOLIVIA,
        'gm.analyze_convergence_clubs(df, "ln_gdppc", gdf=gdf)',
        "display(result.df.head())\ndisplay(result.fig)\n" + READING,
    ),
    "growth_cross_section": Example(
        "Turn initial and final observations into one row per Bolivian province. Growth is the log change divided by elapsed years.",
        BOLIVIA,
        """growth = gm.growth_cross_section(df, "gdppc", start=2012, end=2022)
display(growth.head())""",
    ),
    "analyze_spatial_model": result(
        "Fit a spatial Durbin model to province growth and initial income. Inspect the impact table, which accounts for feedback through neighbors.",
        BOLIVIA_CS,
        """gm.analyze_spatial_model(
    cs, "growth", ["ln_initial"], gdf=gdf, model="sdm", n_draws=300
)""",
        "display(result.gt)",
    ),
    "analyze_spatial_diagnostics": result(
        "Use Lagrange-multiplier diagnostics on an OLS growth model to screen for residual spatial dependence. Treat the recommendation as a starting point, not an automatic choice.",
        BOLIVIA_CS,
        'gm.analyze_spatial_diagnostics(cs, "growth", ["ln_initial"], gdf=gdf)',
        "print(result.recommendation)\nprint(result.reasoning)",
    ),
    "analyze_spatial_panel_model": result(
        "Fit a two-way fixed-effects spatial Durbin model to Baltagi's cigarette demand panel, as Stata's xsmle does. The impacts include feedback through neighboring states, and the Wald tests ask whether the model simplifies to SAR or SEM.",
        CIGARETTES,
        """gm.analyze_spatial_panel_model(
    df, w=w, model="sdm", fe_type="both", impacts_vcov="dm"
)""",
        """display(result.gt)
display(result.impacts)
display(result.wald)
# Lee-Yu: the same model without the incidental-parameter bias in sigma2 and rho.
leeyu = gm.analyze_spatial_panel_model(
    df, w=w, fe_type="both", leeyu=True, impacts_vcov="dm"
)
print(f"rho: {result.rho:.4f} direct vs {leeyu.rho:.4f} Lee-Yu")
display(result.fig)""",
    ),
    "analyze_spatial_model_by_weights": result(
        "Change the neighbors while keeping the regression specification fixed. Compare the impact estimates under queen contiguity and six nearest neighbors, with 90% intervals (alpha=0.10).",
        BOLIVIA_CS,
        """gm.analyze_spatial_model_by_weights(
    cs, "growth", ["ln_initial"], gdf=gdf,
    weights={
        "Queen": gm.make_weights(gdf, method="queen"),
        "6 nearest": gm.make_weights(gdf, method="knn", k=6),
    },
    model="sdm", n_draws=300,
    alpha=0.10,  # 90% intervals; the default 0.05 draws 95%
)""",
        "display(result.fig)",
    ),
    "analyze_markov_transitions": result(
        "Estimate how provinces move between GDP-per-person classes. A large diagonal entry means staying in the same class was common.",
        BOLIVIA,
        'gm.analyze_markov_transitions(df, "gdppc", k=4)',
        "display(result.gt)",
        "dynamics",
    ),
    "analyze_spatial_markov": result(
        "Compare income-class transitions conditional on neighboring provinces' income classes. This is descriptive, not a causal effect of neighbors.",
        BOLIVIA,
        'gm.analyze_spatial_markov(df, "gdppc", gdf=gdf, k=4, m=4)',
        "display(result.df.head())\ndisplay(result.fig)\n" + READING,
        "dynamics",
    ),
    "analyze_inequality_over_time": result(
        "Compare the Gini and Theil trends for provincial GDP per person. The observations are provinces; these are not household inequality estimates.",
        BOLIVIA,
        'gm.analyze_inequality_over_time(df, "gdppc", measures=("gini", "theil"))',
        "display(result.df.head())\ndisplay(result.fig)",
    ),
    "analyze_theil_decomposition": result(
        "Split province-level Theil inequality into differences between departments and dispersion within departments.",
        BOLIVIA,
        'gm.analyze_theil_decomposition(df, "gdppc", "name1")',
        "display(result.df.head())\ndisplay(result.fig)",
    ),
    "analyze_gwr": result(
        "Fit a local regression to a seeded simulated lattice. Look for the eastward increase in the planted association using one shared bandwidth.",
        LOCAL,
        'gm.analyze_gwr(df, "y", ["x"], gdf=gdf, bw=35, tiles=None)',
        'display(result.df[["unit", "x_coef", "x_significant"]].head())\ndisplay(result.figs["x"])',
    ),
    "analyze_mgwr": result(
        "Fit multiscale GWR to a seeded simulated lattice. Inspect the per-term bandwidths and the mapped standardized local slope.",
        LOCAL,
        'gm.analyze_mgwr(df, "y", ["x"], gdf=gdf, max_iter=20, tiles=None)',
        'display(result.gt_bw)\ndisplay(result.df[["unit", "x_coef", "x_significant"]].head())\ndisplay(result.figs["x"])',
    ),
}


# Each sandbox generates its own data from a known process. Use one focal parameter;
# the learner can change it and rerun while keeping the seed fixed.
SANDBOXES = {
    "learn_spatial_autocorrelation": (
        "rho=0.7, n_sims=4, permutations=99",
        "Change rho to 0 and compare the simulated fields and Moran's I.",
    ),
    "learn_spatial_weights": (
        "k=4, permutations=99",
        "Change k to see how the neighbor definition changes the results.",
    ),
    "learn_lisa_clusters": (
        "shift=2.5, permutations=99",
        "Lower shift and look for missed planted hot and cold spots.",
    ),
    "learn_spatial_spillovers": (
        "rho=0.4, gamma=0.5, n_draws=300",
        "Set gamma to zero and see whether feedback through rho can still produce indirect effects.",
    ),
    "learn_omitted_spatial_lag": (
        "rho=0.7",
        "Compare estimated OLS and SAR slopes against the planted slope.",
    ),
    "learn_spatial_panel_effects": (
        "time_shock_sd=1.0",
        "Set time_shock_sd to zero and check whether the two specifications now agree on rho.",
    ),
    "learn_beta_convergence": (
        "convergence_rate=0.03",
        "Reduce the planted convergence rate and compare it with the fitted rate.",
    ),
    "learn_sigma_convergence": (
        "rho=0.90",
        "Increase rho toward one and inspect how slowly dispersion contracts.",
    ),
    "learn_convergence_clubs": (
        "levels=(10.0, 9.0)",
        "Move the two steady states closer together and check the inferred clusters.",
    ),
    "learn_markov_chains": (
        "n_units=100, n_periods=20",
        "Compare the estimated and planted matrices; try a smaller sample to see sampling variation.",
    ),
    "learn_spatial_markov": (
        "contextual=0.25",
        "Compare the neighbor-conditioned probabilities, then set contextual to zero.",
    ),
    "learn_theil_decomposition": (
        "gaps=(0.0, 0.5, 1.0)",
        "Increase the gaps and observe the between-group contribution to Theil inequality.",
    ),
}
for method, (args, question) in SANDBOXES.items():
    EXAMPLES[method] = result(
        "This teaching function simulates its own data; no download is needed. "
        + question,
        "",
        f"gm.{method}({args}, seed=42)",
        "display(result.data.head())\ndisplay(result.df.head())\ndisplay(result.fig)\n"
        + READING,
        "dynamics" if method in {"learn_markov_chains", "learn_spatial_markov"} else "",
    )

EXAMPLES.update(
    {
        "load_cigarettes": Example(
            "Load Baltagi's US cigarette demand panel with its state contiguity weights. There is no geometry: pass the weights to the spatial panel estimator.",
            "",
            """weights, panel, dictionary = gm.data.load_cigarettes()
print(f"{weights.n} states; {len(panel):,} observations; {panel['year'].min()}-{panel['year'].max()}")
display(panel[["state", "year", "logc", "logp", "logy"]].head())
display(dictionary)""",
        ),
        "read_gdf": Example(
            "Validate district geometries loaded from the case study. The same function accepts a GeoJSON or GeoPackage path.",
            INDIA,
            'geometry = gm.read_gdf(gdf, entity="statedist")\nprint(geometry.crs)\ndisplay(geometry[["statedist"]].head())',
        ),
        "make_weights": Example(
            "Build row-standardized weights for six nearest districts and inspect one row of the spatial weights matrix.",
            INDIA,
            """weights = gm.make_weights(gdf, method="knn", k=6)
unit = weights.id_order[0]
display(list(zip(weights.neighbors[unit], weights.weights[unit])))""",
        ),
        "set_panel": Example(
            "Declare the province ID and observation year on a plain data frame. Later analyses can infer those keys.",
            "_, raw, _ = gm.data.load_bolivia()",
            """panel = gm.set_panel(raw, entity="gid", time="year")
print(gm.resolve_panel(panel))
display(panel[["gid", "year", "gdppc"]].head())""",
        ),
        "resolve_panel": Example(
            "Retrieve the registered keys and then pass explicit overrides to see how precedence works.",
            BOLIVIA,
            """print("Stored keys:", gm.resolve_panel(df))
copy = df.assign(province_code=df["gid"])
print("Explicit keys:", gm.resolve_panel(copy, entity="province_code", time="year"))""",
        ),
        "set_labels": Example(
            "Set a display label from a mapping without renaming the underlying GDP column.",
            "_, df, _ = gm.data.load_bolivia()",
            """labeled = gm.set_labels(df, {"gdppc": "GDP per person (2021 PPP US dollars)"})
print(gm.resolve_label(labeled, "gdppc"))
display(labeled[["gdppc"]].head())""",
        ),
        "resolve_label": Example(
            "Compare a dictionary label, an explicit override, and the fallback for an unknown term.",
            BOLIVIA,
            """print(gm.resolve_label(df, "gdppc"))
print(gm.resolve_label(df, "gdppc", label="GDP per person"))
print(gm.resolve_label(df, "unknown_term"))""",
        ),
        "set_roles": Example(
            "Declare the outcome and predictors once, then fit a model without passing them again.",
            BOLIVIA_CS,
            """model_data = gm.set_roles(cs, outcome="growth", covariates=["ln_initial"])
model = gm.analyze_spatial_model(model_data, gdf=gdf, model="ols")
display(model.gt)""",
        ),
        "build_data_dict": Example(
            "Infer labels and data types for a small subset of the provincial data. Review the proposed labels and roles before using them.",
            "_, df, _ = gm.data.load_bolivia()",
            """columns = ["gid", "year", "gdppc"]
data_dict = gm.build_data_dict(df[columns], entity="gid", time="year")
display(data_dict)""",
        ),
        "set_palette": Example(
            "Use the colorblind palette for a map, then restore the previous package-wide setting.",
            INDIA,
            """previous = gm.get_palette()
try:
    gm.set_palette("colorblind")
    print("Active palette:", gm.get_palette())
    display(gm.explore_choropleth_map(df, "ntl_total", gdf=gdf, period=2010, tiles=None).fig)
finally:
    gm.set_palette(previous)""",
        ),
        "get_palette": Example(
            "Check the active palette before plotting the provincial GDP distribution. The getter does not change any setting.",
            BOLIVIA,
            """print("Current palette:", gm.get_palette())
display(gm.explore_distribution_over_time(df, "gdppc").fig)""",
        ),
        "set_theme": Example(
            "Draw the same LISA cluster map in both themes. The setting is package-wide; restore the previous theme afterwards, or pass theme= to a single call instead.",
            INDIA_W,
            """previous = gm.get_theme()
try:
    gm.set_theme("light")
    light = gm.explore_lisa_cluster_map(df, "log_ntl_pc_1996", gdf=gdf, w=w, period=1996, panels="map")
    display(light.fig)
finally:
    gm.set_theme(previous)
# One call can override the package-wide theme without changing it.
dark = gm.explore_lisa_cluster_map(
    df, "log_ntl_pc_1996", gdf=gdf, w=w, period=1996, panels="map", theme="dark"
)
display(dark.fig)
print("Package-wide theme is still:", gm.get_theme())""",
        ),
        "get_theme": Example(
            "Check which theme new figures will use before drawing a map. The getter does not change any setting.",
            BOLIVIA,
            """print("Current theme:", gm.get_theme())
display(gm.explore_choropleth_map(df, "gdppc", gdf=gdf, period=2012).fig)""",
        ),
        "explain": Example(
            "Read the method explainer for beta convergence, then compare it with the interpretation of a provincial example.",
            BOLIVIA,
            """from IPython.display import Markdown

display(Markdown(gm.explain("beta_convergence").to_markdown()))
display(Markdown(gm.analyze_beta_convergence(df, "gdppc").interpret()))""",
        ),
        "list_topics": Example(
            "Browse canonical explainer keys and open one. This registry requires no dataset.",
            "",
            """topics = gm.list_topics()
print([topic for topic in topics if "convergence" in topic])
print(gm.explain("beta_convergence").to_markdown()[:400])""",
        ),
        "load_india_raw": Example(
            "Fetch the original wide India district inputs instead of the analysis-ready long panel.",
            "",
            """geometry, wide = gm.data.load_india_raw()
print(geometry.shape, wide.shape)
display(wide.iloc[:5, :8])""",
        ),
        "load_bolivia_raw": Example(
            "Read the national source table and its original geometry without reshaping. This raw loader returns the table first.",
            "",
            """raw, geometry = gm.data.load_bolivia_raw(level="adm0")
print(raw.shape, geometry.shape)
display(raw.head())""",
        ),
        "clear_cache": Example(
            "See what clearing the download cache does using a temporary directory. The notebook never deletes your existing cache.",
            "",
            dedent('''
            import os
            import subprocess
            import sys
            from tempfile import TemporaryDirectory

            check = """
            from pathlib import Path
            import os
            from geometrics.data import clear_cache, load_india_states

            cache = Path(os.environ["GEOMETRICS_DATA_DIR"])
            load_india_states()
            print("Downloaded files:", len(list(cache.rglob("*"))))
            assert any(cache.iterdir())
            clear_cache()
            assert not cache.exists()
            print("The temporary cache is gone. Next load downloads the files again.")
            """
            with TemporaryDirectory() as scratch:
                cache = os.path.join(scratch, "geometrics-demo")
                subprocess.run(
                    [sys.executable, "-c", check],
                    env={**os.environ, "GEOMETRICS_DATA_DIR": cache}, check=True,
                )
        ''').strip(),
        ),
    }
)

LOADERS = {
    "load_india": (
        "",
        "statedist",
        "ntl_pc",
        "Load the India district panel of observed nighttime lights. Lights per person (ntl_pc) exist only in 1996 and 2010, the endpoints of the source paper's convergence analysis; the other years are missing.",
    ),
    "load_india_states": (
        "",
        "region",
        "ntl_pc",
        "Load the single-year India state-level lights-per-person cross-section.",
    ),
    "load_bolivia": (
        "",
        "gid",
        "gdppc",
        "Load the original Bolivian province estimates, not the harmonized 2025 geography.",
    ),
    "load_bolivia343": (
        "",
        "geo_id",
        "gdppc",
        "Load the 343-unit modeled GDP panel. The per-capita denominator is the harmonized INE population projection, not modeled grid population.",
    ),
    "load_bolivia_harmonized": (
        'level="adm2"',
        "geo_id",
        "gdppc",
        "Load provinces on the same fixed geography as the municipal panel. Change the level to adm1 or adm3 for the nested alternatives.",
    ),
    "load_bolivia_departments": (
        "",
        "gid",
        "gdppc",
        "Load the department-level GDP estimates in the original source geography.",
    ),
    "load_bolivia_grid": (
        "",
        "cell",
        "gdppc",
        "Load the quarter-degree source grid. Cells are not municipalities; use the compound cell ID.",
    ),
}
for method, (args, key, outcome, note) in LOADERS.items():
    EXAMPLES[method] = Example(
        note,
        "",
        f'''geometry, panel, dictionary = gm.data.{method}({args})
print(f"{{len(geometry):,}} geometries; {{len(panel):,}} observations; CRS: {{geometry.crs}}")
display(panel[["{key}", "year", "{outcome}"]].head())
display(dictionary.loc[dictionary["var_name"].isin(["{key}", "year", "{outcome}"])])''',
    )

APPS = {
    "ExploreApp": "choropleths and spatial dependence",
    "AnalyzeApp": "convergence and spatial modeling",
    "LearnApp": "simulated examples and method explainers",
}
for method, module in APPS.items():
    EXAMPLES[method] = Example(
        f"Load a sample dataset and see how to start the Streamlit app for {module}. "
        "Colab cannot directly open the app's localhost browser tab. The executable cell "
        "inspects the launcher without starting a server; the notebook gives the command "
        "to open the full app from a local Python session.",
        INDIA,
        f"""import shlex
from geometrics.streamlit_app import {method}

command = {method}(run=False, port=8501, headless=True)
print(shlex.join(command))""",
        "streamlit",
    )
