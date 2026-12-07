"""Known-answer teaching recipes for the GeoMetrics API reference."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Check:
    lesson: str
    data: str
    verify: str
    experiment: str
    extra: str = ""
    #: Optional code that reproduces published results on the case-study data. It runs
    #: after ``PAPER_DATA`` in a "Replicate the published paper" section.
    paper: str = ""


PAPER_INTRO = (
    "The known-answer check above uses a planted truth. This section reproduces the "
    "published results of Mendez, Kabiraj & Li (2026), *Regional growth, convergence, "
    "and spatial spillovers in India: A reproducible view from outer space* (REGION), "
    "from the case-study data that `gm.data.load_india()` downloads. The paper reports "
    "three decimals, so point estimates must fall within 0.0005 of the published "
    "values, Monte-Carlo standard errors within 0.001 (they differ by draw) and AIC "
    "within 1."
)
#: The paper's inputs: lights per person in 1996 and 2010, and its spatial weights
#: (six nearest neighbors on WGS84 district centroids, row-standardized).
PAPER_DATA = """\
import numpy as np
import pandas as pd

gdf, df, dictionary = gm.data.load_india()
df = gm.set_labels(df, dictionary, set_panel=True)
w = gm.make_weights(gdf, method="knn", k=6, crs=None)
# The paper's 16 geographic and socioeconomic controls (the initial level is the regressor).
controls = [
    v for v in dictionary.loc[dictionary["role"] == "covariate", "var_name"]
    if v != "log_ntl_pc_1996"
]
"""


GRID = """\
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

side = 8
r, c = np.indices((side, side)).reshape(2, -1)
units = [f"u{i:02}" for i in range(side**2)]
gdf = gpd.GeoDataFrame(
    {"unit": units},
    geometry=[box(j * 1000, i * 1000, (j + 1) * 1000, (i + 1) * 1000)
              for i, j in zip(r, c)],
    crs="EPSG:3857",
)
"""
PANEL = (
    GRID
    + """\
rho = 0.80
initial_deviation = np.linspace(-1.5, 1.5, len(units))
rows = []
for t in range(6):
    log_y = 8 + 0.05 * t + rho**t * initial_deviation
    rows.append(pd.DataFrame({"unit": units, "year": 2000 + t, "y": np.exp(log_y)}))
df = gm.set_panel(pd.concat(rows, ignore_index=True), entity="unit", time="year")
"""
)
SPATIAL = (
    GRID
    + """\
from libpysal.weights import lat2W

# The true graph is independent of GeoMetrics' weight builder.
w = lat2W(side, side, rook=True)
w.remap_ids(units)
w.transform = "r"
W = w.sparse.toarray()
rng = np.random.default_rng(42)
x = rng.normal(size=len(units))
"""
)
SDM = (
    SPATIAL
    + """\
rho, beta, gamma = 0.45, 1.2, 0.55
S = np.linalg.solve(np.eye(len(x)) - rho * W, beta * np.eye(len(x)) + gamma * W)
y = np.linalg.solve(
    np.eye(len(x)) - rho * W,
    1 + beta * x + gamma * (W @ x) + rng.normal(scale=0.15, size=len(x)),
)
df = gm.set_panel(pd.DataFrame({"unit": units, "year": 2000, "x": x, "y": y}),
                  entity="unit", time="year")
"""
)
HOT = (
    SPATIAL
    + """\
# A contiguous positive block, a contiguous negative block, and small background noise.
y = rng.normal(scale=0.12, size=len(units))
y[(r < 3) & (c < 3)] += 4
y[(r >= 5) & (c >= 5)] -= 4
df = gm.set_panel(pd.DataFrame({"unit": units, "year": 2000, "y": y}),
                  entity="unit", time="year")
"""
)
LOCAL = (
    GRID
    + """\
rng = np.random.default_rng(20260702)
x = rng.normal(size=len(units))
truth = 1 + c / 7
y = 0.5 + truth * x + rng.normal(scale=0.10, size=len(units))
df = gm.set_panel(pd.DataFrame({"unit": units, "year": 2020, "x": x, "y": y}),
                  entity="unit", time="year")
"""
)
CLUBS = """\
import numpy as np
import pandas as pd

# Two distinct steady states; within-group heterogeneity decays over time.
rng = np.random.default_rng(42)
truth = np.repeat([0, 1], 15)
level = np.repeat([10.0, 9.0], 15)
initial = rng.normal(scale=0.28, size=len(level))
df = pd.DataFrame([
    (f"u{i:02}", t, level[i] + initial[i] * 0.87**t, truth[i])
    for i in range(len(level)) for t in range(35)
], columns=["unit", "year", "y", "truth"])
df = gm.set_panel(df, entity="unit", time="year")
"""
MOBILITY = """\
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
P = np.array([[0.85, 0.15], [0.25, 0.75]])
state = np.empty((500, 21), dtype=int)
state[:, 0] = np.arange(len(state)) % 2
for t in range(1, state.shape[1]):
    state[:, t] = rng.random(len(state)) >= P[state[:, t - 1], 0]
# Both states remain on opposite sides of the fixed income cutoff at 30.
level = 10 + 40 * state + rng.uniform(-0.01, 0.01, size=state.shape)
df = pd.DataFrame({
    "unit": np.repeat(np.arange(len(state)), state.shape[1]),
    "year": np.tile(np.arange(state.shape[1]), len(state)),
    "y": level.ravel(),
})
df = gm.set_panel(df, entity="unit", time="year")
"""
INEQUALITY = """\
import numpy as np
import pandas as pd

# Two equal-size groups, with identical incomes inside each group.
df = pd.DataFrame({
    "unit": [0, 1, 2, 3] * 4,
    "year": np.repeat(np.arange(2000, 2004), 4),
    "group": ["A", "A", "B", "B"] * 4,
    "y": [2., 2., 2., 2., 1., 1., 3., 3., 1., 1., 4., 4., 1., 1., 5., 5.],
})
df = gm.set_panel(df, entity="unit", time="year")
"""
CHECKS = {}

CHECKS.update(
    {
        "explore_choropleth_map": Check(
            "A map must join values by ID, not by row order. We shuffle the 2003 observations before plotting.",
            PANEL,
            """known = df[df.year == 2003].set_index("unit")["y"].sort_index()
result = gm.explore_choropleth_map(
    df.sample(frac=1, random_state=42), "y", gdf=gdf,
    period=2003, tiles=None, scheme=None,
)
shown = result.df.set_index("unit").sort_index()["y"]
np.testing.assert_allclose(shown, known)
assert result.period == 2003 and len(result.fig.data) == 1
display(result.fig)""",
            "Change the period and predict which synthetic cells become more alike.",
        ),
        "explore_connectivity_map": Check(
            "On a rook lattice, a corner has two neighbors, a noncorner edge has three, and an interior unit has four.",
            SPATIAL,
            """result = gm.explore_connectivity_map(gdf, w=w)
expected_mean = 4 * (side - 1) / side
print("Expected and returned mean degrees:", expected_mean, result.mean_neighbors)
assert (result.min_neighbors, result.max_neighbors, result.n_components) == (2, 4, 1)
np.testing.assert_allclose(result.mean_neighbors, expected_mean)
display(result.fig)""",
            "Change rook to queen in lat2W. Predict the new corner and interior degrees.",
        ),
        "explore_moran_plot": Check(
            "Reconstruct Moran's I by hand from the centered values and an independently defined row-standardized graph.",
            HOT,
            """z = y - y.mean()
expected = z @ W @ z / (z @ z)
result = gm.explore_moran_plot(df, "y", gdf=gdf, w=w, period=2000, permutations=99)
print(f"Manual I = {expected:.4f}; GeoMetrics I = {result.moran_i:.4f}")
np.testing.assert_allclose(result.moran_i, expected, rtol=1e-10)
assert result.moran_i > 0
display(result.fig)""",
            "Shuffle y across cells. Why does the distribution stay the same while spatial association changes?",
        ),
        "explore_lisa_cluster_map": Check(
            "Plant two blocks. The center of the high block should be High-High, and the center of the low block should be Low-Low.",
            HOT,
            """result = gm.explore_lisa_cluster_map(
    df, "y", gdf=gdf, w=w, period=2000, permutations=499, seed=42, tiles=None
)
clusters = result.df.set_index("entity")["cluster"]
assert clusters.loc[units[side + 1]] == "High-High"
assert clusters.loc[units[6 * side + 6]] == "Low-Low"
# A false-discovery-rate correction can only remove clusters, never add them.
fdr = gm.explore_lisa_cluster_map(
    df, "y", gdf=gdf, w=w, period=2000, permutations=499, seed=42, tiles=None,
    adjust="fdr",
)
flagged = set(result.df.loc[result.df["cluster"] != "Not significant", "entity"])
flagged_fdr = set(fdr.df.loc[fdr.df["cluster"] != "Not significant", "entity"])
assert flagged_fdr <= flagged
assert (fdr.df["p_adj"] >= fdr.df["p_sim"]).all()
print(f"{len(flagged)} clusters unadjusted, {len(flagged_fdr)} after FDR")
display(result.fig)""",
            'Inspect the block edges. Why might a known high cell there fail the local significance filter? Then try adjust="bonferroni" with permutations=499: how many cells can still be significant?',
        ),
        "explore_moran_over_time": Check(
            "Moran's I is unchanged by a positive rescaling and a common shift. Each synthetic period rescales the same pattern.",
            HOT
            + """
frames = [df.assign(year=2000 + t, y=(t + 1) * y + 2 * t) for t in range(4)]
df = gm.set_panel(pd.concat(frames, ignore_index=True), entity="unit", time="year")
""",
            """z = y - y.mean()
expected = z @ W @ z / (z @ z)
result = gm.explore_moran_over_time(df, "y", gdf=gdf, w=w, permutations=99)
assert result.df["period"].tolist() == [2000, 2001, 2002, 2003]
np.testing.assert_allclose(result.df["moran_i"], expected, rtol=1e-10)
display(result.df)""",
            "Replace the spatial order of y in just one period. Which row of the output should change?",
        ),
        "explore_distribution_over_time": Check(
            "The two years differ only by scale. Dividing each period by its mean should make their kernel densities identical.",
            PANEL
            + """
base = df.loc[df.year == 2000]
df = gm.set_panel(pd.concat([base, base.assign(year=2001, y=5 * base.y)]),
                  entity="unit", time="year")
""",
            """result = gm.explore_distribution_over_time(df, "y", relative=True)
a, b = [block.sort_values("value") for _, block in result.df.groupby("time")]
np.testing.assert_allclose(a["value"], b["value"])
np.testing.assert_allclose(a["density"], b["density"], atol=1e-12)
display(result.fig)""",
            "Turn relative=False and see why the second density shifts when levels rather than relative positions are plotted.",
        ),
        "explore_spacetime_heatmap": Check(
            "Every plotted cell must match its original unit and year, even if the input arrives out of order.",
            PANEL,
            """result = gm.explore_spacetime_heatmap(df.sample(frac=1, random_state=42), "y")
expected = df.pivot(index="unit", columns="year", values="y")
shown = result.df.reindex(index=expected.index, columns=expected.columns)
np.testing.assert_allclose(shown, expected)
assert result.df.shape == (64, 6)
display(result.fig)""",
            "Change the sort option. The row order should move but the unit-year values should not.",
        ),
        "growth_cross_section": Check(
            "With the synthetic log-income path, annualized growth is 0.05 plus a known multiple of the initial deviation.",
            PANEL,
            """expected = 0.05 + (rho**5 - 1) / 5 * initial_deviation
result = gm.growth_cross_section(df, "y", start=2000, end=2005).set_index("unit")
np.testing.assert_allclose(result.loc[units, "growth"], expected, atol=1e-12)
display(result.head())""",
            "End in 2003 instead. Derive the new annualized growth formula before rerunning.",
        ),
        "analyze_beta_convergence": Check(
            "Since log deviations shrink by rho each year, regressing annualized growth on initial log income has true slope (rho^5 - 1)/5.",
            PANEL,
            """expected_beta = (rho**5 - 1) / 5
expected_speed = -np.log(rho)
result = gm.analyze_beta_convergence(df, "y", start=2000, end=2005)
print(f"True / recovered slope: {expected_beta:.5f} / {result.beta_total:.5f}")
print(f"True / recovered convergence speed: {expected_speed:.5f} / {result.speed:.5f}")
np.testing.assert_allclose(result.beta_total, expected_beta, atol=1e-10)
np.testing.assert_allclose(result.speed, expected_speed, atol=1e-10)

# alpha=0.10: the shaded band is the 90% (t-based) confidence interval of the fitted
# line. Add seeded noise so the band has width, then rebuild it with numpy and scipy.
from scipy.stats import t as student_t

noisy = df.copy()
noisy["y"] *= np.exp(np.random.default_rng(1).normal(scale=0.02, size=len(df)))
banded = gm.analyze_beta_convergence(
    noisy, "y", entity="unit", time="year", start=2000, end=2005, alpha=0.10
)
cs = banded.df.sort_values("initial")
X = np.column_stack([np.ones(len(cs)), np.log(cs["initial"].to_numpy())])
g = cs["growth"].to_numpy()
coef = np.linalg.lstsq(X, g, rcond=None)[0]
s2 = np.sum((g - X @ coef) ** 2) / (len(g) - 2)
se_fit = np.sqrt(s2 * np.einsum("ij,jk,ik->i", X, np.linalg.inv(X.T @ X), X))
band = next(trace for trace in banded.fig.data if trace.fill == "toself")
upper = X @ coef + student_t.ppf(0.95, len(g) - 2) * se_fit
np.testing.assert_allclose(np.asarray(band.y[: len(g)], dtype=float), upper, rtol=1e-8)
assert band.name == "90% CI"
display(result.fig)""",
            "Try rho=1 for no catch-up. Then add small seeded disturbances and distinguish truth from the noisy estimate.",
            paper="""# Fig. 2: the unconditional slope -0.020, a speed of 2.3% a year and a ~30-year half-life.
ols = gm.analyze_beta_convergence(df, "ntl_pc")
assert ols.n_obs == 520 and ols.horizon == 14
assert abs(ols.beta_total - (-0.020)) < 5e-4
assert round(ols.speed * 100, 1) == 2.3 and round(ols.half_life) == 30

# Table 2, Model 1: the spatial Durbin model's impacts (estimate, standard error).
sdm = gm.analyze_beta_convergence(df, "ntl_pc", model="sdm", gdf=gdf, w=w)
published = {"direct": (-0.021, 0.002), "indirect": (-0.001, 0.006), "total": (-0.022, 0.006)}
rows = []
for effect, (estimate, se) in published.items():
    got, got_se = getattr(sdm, f"beta_{effect}"), getattr(sdm, f"se_{effect}")
    rows.append({"effect": effect, "published": estimate, "geometrics": got,
                 "published SE": se, "geometrics SE": got_se})
    assert abs(got - estimate) < 5e-4 and abs(got_se - se) < 1e-3
assert abs(sdm.aic - (-2292)) < 1
# Table 3, Model 1 SDM: 2.6% a year, a 27-year half-life.
assert round(sdm.speed * 100, 1) == 2.6 and round(sdm.half_life) == 27
display(pd.DataFrame(rows).round(4))""",
        ),
        "analyze_sigma_convergence": Check(
            "When every log-income deviation shrinks by rho each year, log standard deviation has slope log(rho).",
            PANEL,
            """expected = np.log(rho)
result = gm.analyze_sigma_convergence(df, "y")
print(f"True / recovered log-dispersion slope: {expected:.5f} / {result.std_slope:.5f}")
np.testing.assert_allclose(result.std_slope, expected, atol=1e-10)
np.testing.assert_allclose(result.df["std"] / result.df["std"].iloc[0], rho**np.arange(6))
# The Gini and the coefficient of variation are measured on the levels.
level = df.loc[df["year"] == 2000, "y"].to_numpy()
gini = np.abs(level[:, None] - level[None, :]).mean() / (2 * level.mean())
np.testing.assert_allclose(result.df["gini"].iloc[0], gini, rtol=1e-10)
np.testing.assert_allclose(result.df["cv"].iloc[0], level.std(ddof=1) / level.mean(), rtol=1e-10)
# Two snapshots: the endpoints mode compares 2000 with 2005 directly.
ends = gm.analyze_sigma_convergence(df, "y", method="endpoints")
print(f"True / recovered 2005-to-2000 SD ratio: {rho**5:.5f} / {ends.std_end / ends.std_start:.5f}")
np.testing.assert_allclose(ends.std_end / ends.std_start, rho**5, rtol=1e-12)
np.testing.assert_allclose(ends.std_change, rho**5 - 1, rtol=1e-12)
display(result.fig)""",
            "Try rho above 1 and predict the sign of the fitted sigma trend.",
            paper="""# "The standard deviation of log per-capita luminosity falls from 1.09 in 1996 to
# 0.95 in 2010, a 13.5% reduction."
result = gm.analyze_sigma_convergence(df, "ntl_pc", method="endpoints")
print(f"SD of log NTL per capita: {result.std_start:.4f} (1996) -> {result.std_end:.4f} (2010), "
      f"{result.std_change:+.1%}")
assert (result.start, result.end, result.n_units) == (1996, 2010, 520)
assert round(result.std_start, 2) == 1.09 and round(result.std_end, 2) == 0.95
assert abs(result.std_change - (-0.135)) < 5e-4
display(result.gt)""",
        ),
        "compare_beta_convergence": Check(
            "Two noise-free panels contract at known rates, rho = 0.70 and rho = 0.90 a year. Each stacked column must carry its own planted slope (rho^5 - 1)/5, speed -log(rho) and half-life log(2)/speed.",
            GRID
            + """\
initial_deviation = np.linspace(-1.5, 1.5, len(units))


def panel(rho):
    rows = []
    for t in range(6):
        log_y = 8 + 0.05 * t + rho**t * initial_deviation
        rows.append(pd.DataFrame({"unit": units, "year": 2000 + t, "y": np.exp(log_y)}))
    return gm.set_panel(pd.concat(rows, ignore_index=True), entity="unit", time="year")
""",
            """rhos = {"Fast": 0.70, "Slow": 0.90}
fits = {name: gm.analyze_beta_convergence(panel(rho), "y") for name, rho in rhos.items()}
result = gm.compare_beta_convergence(fits)
summary = result.summary.set_index("column")
for name, rho in rhos.items():
    row = summary.loc[f"{name} · OLS"]
    assert row["total"] == fits[name].beta_total  # the cell is the fit's own estimate
    np.testing.assert_allclose(row["total"], (rho**5 - 1) / 5, atol=1e-10)
    np.testing.assert_allclose(row["speed"], -np.log(rho), atol=1e-10)
    np.testing.assert_allclose(row["half_life"], np.log(2) / -np.log(rho), atol=1e-8)

# alpha=0.10 draws 90% intervals: each whisker spans norm.ppf(0.95) standard errors.
# (Seeded noise gives the estimate a standard error to draw.)
from scipy.stats import norm

noisy = panel(0.80)
noisy["y"] *= np.exp(np.random.default_rng(3).normal(scale=0.05, size=len(noisy)))
fit = gm.analyze_beta_convergence(noisy, "y")
ninety = gm.compare_beta_convergence({"Noisy": fit}, alpha=0.10)
total = next(trace for trace in ninety.fig.data if "<br>Total:" in trace.hovertemplate)
np.testing.assert_allclose(total.error_x.array, [norm.ppf(0.95) * fit.se_total])
assert ninety.alpha == 0.10
display(result.gt)""",
            "Add a third panel with rho = 1. Predict its slope, speed and half-life before rerunning.",
            paper="""# Tables 2 and 3: Models 1-4, OLS beside the spatial Durbin model.
specs = {
    "Model 1": (None, None),
    "Model 2": (None, "state"),
    "Model 3": (controls, None),
    "Model 4": (controls, "state"),
}
fits = {
    name: gm.analyze_beta_convergence(
        df, "ntl_pc", x, model="sdm", gdf=gdf, w=w, fixed_effects=fe
    )
    for name, (x, fe) in specs.items()
}
table = gm.compare_beta_convergence(fits)
summary = table.summary.set_index("column")
# Published: OLS total, SDM direct / indirect / total, AIC (OLS, SDM).
table2 = {
    "Model 1": (-0.020, -0.021, -0.001, -0.022, -1945, -2292),
    "Model 2": (-0.022, -0.021, -0.001, -0.022, -2409, -2468),
    "Model 3": (-0.025, -0.026, -0.015, -0.041, -2211, -2358),
    "Model 4": (-0.025, -0.025, -0.012, -0.037, -2465, -2501),
}
# Published: speed (% a year) and half-life (years), OLS then SDM.
table3 = {
    "Model 1": (2.3, 30, 2.6, 27),
    "Model 2": (2.6, 27, 2.7, 26),
    "Model 3": (3.0, 23, 6.2, 11),
    "Model 4": (3.0, 23, 5.2, 13),
}
for model, (ols_total, direct, indirect, total, aic_ols, aic_sdm) in table2.items():
    ols, sdm = summary.loc[f"{model} · OLS"], summary.loc[f"{model} · SDM"]
    np.testing.assert_allclose(
        [ols["total"], sdm["direct"], sdm["indirect"], sdm["total"]],
        [ols_total, direct, indirect, total], atol=5e-4,
    )
    np.testing.assert_allclose([ols["aic"], sdm["aic"]], [aic_ols, aic_sdm], atol=1)
    speed_ols, half_ols, speed_sdm, half_sdm = table3[model]
    assert round(ols["speed"] * 100, 1) == speed_ols and round(ols["half_life"]) == half_ols
    assert round(sdm["speed"] * 100, 1) == speed_sdm and round(sdm["half_life"]) == half_sdm
display(table.gt)

# "Once district-level controls are introduced (Models 3 and 4), the indirect effects
# become ... statistically significant at the 10% level": their 90% intervals clear
# zero (alpha=0.10), and those of Models 1 and 2 do not.
from scipy.stats import norm

ninety = gm.compare_beta_convergence(fits, alpha=0.10)
z = norm.ppf(0.95)
clear = {
    model: abs(summary.loc[f"{model} · SDM", "indirect"])
    > z * summary.loc[f"{model} · SDM", "se_indirect"]
    for model in specs
}
print(clear)
assert clear == {"Model 1": False, "Model 2": False, "Model 3": True, "Model 4": True}
display(ninety.fig)""",
        ),
        "analyze_convergence_clubs": Check(
            "The two groups converge internally toward different steady states. Compare partitions rather than the arbitrary numeric labels.",
            CLUBS,
            """result = gm.analyze_convergence_clubs(df, "y", hp_filter=False)
estimated = result.membership.set_index("entity").loc[sorted(df.unit.unique()), "club"]
assert result.n_clubs == 2
assert (estimated > 0).all()
np.testing.assert_array_equal(
    estimated.to_numpy()[:, None] == estimated.to_numpy()[None, :],
    truth[:, None] == truth[None, :],
)
display(pd.crosstab(truth, estimated.to_numpy(), rownames=["Planted"], colnames=["Recovered"]))
display(result.fig)""",
            "Bring the two steady states closer together. Is detecting two clubs still easy?",
        ),
        "analyze_spatial_model": Check(
            "Simulate a Durbin model and compute the true impact matrix analytically. With noise, recover the impacts to a stated tolerance, not exactly.",
            SDM,
            """result = gm.analyze_spatial_model(
    df, "y", ["x"], gdf=gdf, w=w, model="sdm", n_draws=300,
)
impacts = result.impacts.iloc[0]
true_direct = np.trace(S) / len(S)
true_total = S.sum(axis=1).mean()
truth = [true_direct, true_total - true_direct, true_total]
estimated = impacts[["direct", "indirect", "total"]].to_numpy(dtype=float)
display(pd.DataFrame({"truth": truth, "estimate": estimated}, index=["direct", "indirect", "total"]))
np.testing.assert_allclose(estimated, truth, atol=0.35)
assert abs(result.rho - rho) < 0.15""",
            "Set gamma to zero. Why can indirect impacts still be nonzero when rho is positive?",
        ),
        "analyze_spatial_panel_model": Check(
            "Simulate a two-way fixed-effects SDM panel with unit and period effects that also move x. Lee-Yu estimates should recover the planted parameters and the total impact (beta + theta) / (1 - rho) within sampling error.",
            SPATIAL
            + """
periods = 12
rho, beta, theta = 0.4, 1.0, 0.5
mu = rng.normal(size=len(units))          # unit effects
gamma = rng.normal(size=periods)          # common period shocks
A = np.linalg.inv(np.eye(len(units)) - rho * W)
rows = []
for t in range(periods):
    xt = rng.normal(size=len(units)) + 0.5 * (mu + gamma[t])
    eps = rng.normal(scale=0.5, size=len(units))
    yt = A @ (beta * xt + theta * (W @ xt) + mu + gamma[t] + eps)
    rows.append(pd.DataFrame({"unit": units, "year": 2000 + t, "x": xt, "y": yt}))
df = gm.set_panel(pd.concat(rows, ignore_index=True), entity="unit", time="year")
""",
            """result = gm.analyze_spatial_panel_model(
    df, "y", ["x"], gdf=gdf, w=w, fe_type="both", leeyu=True, impacts_vcov="dm",
)
est = result.df.set_index(["equation", "term"])
truth = {("Main", "x"): beta, ("Wx", "x"): theta, ("Spatial", "rho"): rho}
z = {k: (est.loc[k, "estimate"] - v) / est.loc[k, "se"] for k, v in truth.items()}
display(pd.DataFrame({"truth": truth, "estimate": est.loc[list(truth), "estimate"], "z": z}))
assert all(abs(value) < 3.5 for value in z.values())
total = result.impacts.iloc[0]
true_total = (beta + theta) / (1 - rho)
assert abs(total["total"] - true_total) < 3.5 * total["se_total"]
assert np.corrcoef(result.fixed_effects["alpha"], mu)[0, 1] > 0.9

# alpha=0.10 draws 90% intervals: each whisker spans norm.ppf(0.95) standard errors.
from scipy.stats import norm

ninety = gm.analyze_spatial_panel_model(
    df, "y", ["x"], gdf=gdf, w=w, fe_type="both", leeyu=True, impacts_vcov="dm",
    alpha=0.10,
)
direct = ninety.fig.data[0]
np.testing.assert_allclose(
    direct.error_x.array, norm.ppf(0.95) * ninety.impacts["se_direct"].to_numpy()
)
display(ninety.fig)""",
            "Refit with fe_type='ind'. The period shocks also move x; predict whether rho rises or falls before rerunning.",
        ),
        "analyze_spatial_diagnostics": Check(
            "A strong outcome lag is planted on a known graph. Test whether the diagnostic flags an omitted spatial lag in the nonspatial baseline.",
            SPATIAL
            + """
rho = 0.7
y = np.linalg.solve(np.eye(len(x)) - rho * W, 1.4 * x + rng.normal(scale=0.30, size=len(x)))
df = gm.set_panel(pd.DataFrame({"unit": units, "year": 2000, "x": x, "y": y}),
                  entity="unit", time="year")
""",
            '''result = gm.analyze_spatial_diagnostics(df, "y", ["x"], gdf=gdf, w=w)
print(result.recommendation)
display(result.df)
lag_row = result.df[result.df["test"] == "robust_lm_lag"]
assert len(lag_row) == 1 and float(lag_row["p"].iloc[0]) < 0.05
assert result.recommendation == "sar"''',
            "Set rho to zero and compare the diagnostics. A significance test can still reject by chance in some samples.",
        ),
        "analyze_spatial_model_by_weights": Check(
            "The data are generated with rook weights. Fit both rook and queen specifications and compare their effects to the same planted target.",
            SDM,
            """queen = gm.make_weights(gdf, method="queen")
result = gm.analyze_spatial_model_by_weights(
    df, "y", ["x"], gdf=gdf, weights={"rook": w, "queen": queen},
    baseline="rook", model="sdm", n_draws=300,
)
true_direct = np.trace(S) / len(S)
true_total = S.sum(axis=1).mean()
truth = np.array([true_direct, true_total - true_direct, true_total])
effects = result.df.set_index("weights")[["direct", "indirect", "total"]]
np.testing.assert_allclose(effects.loc["rook"], truth, atol=0.35)
assert not np.allclose(effects.loc["rook"], effects.loc["queen"])
display(effects.assign(total_error=effects["total"] - true_total))

# alpha=0.10 draws 90% intervals: each whisker spans norm.ppf(0.95) standard errors.
from scipy.stats import norm

ninety = gm.analyze_spatial_model_by_weights(
    df, "y", ["x"], gdf=gdf, weights={"rook": w, "queen": queen},
    baseline="rook", model="sdm", n_draws=300, alpha=0.10,
)
base_total = next(
    trace for trace in ninety.fig.data
    if trace.name == "baseline" and "<br>Total:" in trace.hovertemplate
)
se_rook = ninety.df.set_index("weights").loc["rook", "se_total"]
np.testing.assert_allclose(base_total.error_x.array, [norm.ppf(0.95) * se_rook])
display(ninety.fig)""",
            "Generate the data with the queen graph instead. A correct graph need not give the closest estimate in every noisy sample.",
            paper="""# Table 4: the Model 4 spatial Durbin model (controls + state fixed effects) under
# seven weights matrices. Distance-band weights use India's metric CRS (EPSG:7755).
weights = {
    "4 nearest neighbors": gm.make_weights(gdf, method="knn", k=4, crs=None),
    "6 nearest neighbors (base)": w,
    "8 nearest neighbors": gm.make_weights(gdf, method="knn", k=8, crs=None),
    "Queen contiguity": gm.make_weights(gdf, method="queen"),
    "Rook contiguity": gm.make_weights(gdf, method="rook"),
    "Inverse distance": gm.make_weights(
        gdf, method="inverse_distance", power=1.0, crs="EPSG:7755"),
    "Inverse distance squared": gm.make_weights(
        gdf, method="inverse_distance", power=2.0, crs="EPSG:7755"),
}
cross = df[df["year"] == 1996]  # the growth rate and initial level are cross-sections
result = gm.analyze_spatial_model_by_weights(
    cross, "growth_ntl_pc_9610", ["log_ntl_pc_1996", *controls],
    gdf=gdf, weights=weights, fixed_effects="state", period=1996,
    baseline="6 nearest neighbors (base)",
    alpha=0.10,  # the paper reads the spillovers at the 10% level
)
# Published: direct, indirect, total (and their standard errors), AIC.
table4 = {
    "4 nearest neighbors": (-0.024, -0.008, -0.032, 0.002, 0.005, 0.006, -2468),
    "6 nearest neighbors (base)": (-0.025, -0.012, -0.037, 0.002, 0.007, 0.007, -2501),
    "8 nearest neighbors": (-0.025, -0.011, -0.036, 0.002, 0.008, 0.008, -2485),
    "Queen contiguity": (-0.025, -0.010, -0.035, 0.002, 0.005, 0.005, -2463),
    "Rook contiguity": (-0.025, -0.009, -0.034, 0.002, 0.004, 0.005, -2469),
    "Inverse distance": (-0.025, -0.016, -0.041, 0.002, 0.007, 0.008, -2486),
    "Inverse distance squared": (-0.025, -0.012, -0.037, 0.002, 0.006, 0.006, -2485),
}
effects = result.df.set_index("weights")
for name, (d, i, t, sd, si, st, aic) in table4.items():
    row = effects.loc[name]
    np.testing.assert_allclose(row[["direct", "indirect", "total"]].astype(float), [d, i, t], atol=5e-4)
    np.testing.assert_allclose(
        row[["se_direct", "se_indirect", "se_total"]].astype(float), [sd, si, st], atol=1e-3)
    assert abs(row["aic"] - aic) < 1
display(effects[["direct", "indirect", "total", "aic"]].round(3))

# "The indirect (spillover) component is negative in every specification and
# statistically significant under five of the seven": 90% intervals clear zero.
from scipy.stats import norm

z = norm.ppf(0.95)
significant = {name for name, row in effects.iterrows()
               if abs(row["indirect"]) > z * row["se_indirect"]}
assert (effects["indirect"] < 0).all() and len(significant) == 5
assert set(table4) - significant == {"4 nearest neighbors", "8 nearest neighbors"}
display(result.fig)""",
        ),
        "analyze_markov_transitions": Check(
            "Start 500 independent units in two states and simulate transitions from a known probability matrix P.",
            MOBILITY,
            """result = gm.analyze_markov_transitions(df, "y", bins=[30, 60])
estimated = result.p.to_numpy()
print("Planted transition matrix:\\n", P)
display(result.p)
np.testing.assert_allclose(estimated, P, atol=0.035)""",
            "Use fewer units and see how the sampling error changes. Keep the bins fixed to compare the same states.",
            "dynamics",
        ),
        "analyze_spatial_markov": Check(
            "Plant higher upward mobility when neighbors are richer. Manually count transitions after pooled quantile classification to obtain the exact conditional matrices for this draw.",
            SPATIAL
            + """
state = np.empty((len(x), 31), dtype=int)
state[:, 0] = rng.integers(0, 3, size=len(x))
for t in range(1, state.shape[1]):
    old = state[:, t - 1]
    lag = W @ old
    up = 0.10 + 0.35 * (lag > old)
    down = 0.10 + 0.35 * (lag < old)
    u = rng.random(len(x))
    state[:, t] = np.clip(old + (u < up) - (u > 1 - down).astype(int), 0, 2)
values = 10 + 20 * state + rng.uniform(-0.02, 0.02, size=state.shape)
df = pd.DataFrame({"unit": np.repeat(units, state.shape[1]),
                   "year": np.tile(np.arange(state.shape[1]), len(units)),
                   "y": values.ravel()})
df = gm.set_panel(df, entity="unit", time="year")
""",
            """result = gm.analyze_spatial_markov(df, "y", gdf=gdf, w=w, k=3, m=3, relative=False)
poor = result.p_conditional[0].iloc[0, 1:].sum()
rich = result.p_conditional[-1].iloc[0, 1:].sum()
print(f"Upward mobility with low / high neighbor class: {poor:.3f} / {rich:.3f}")
assert rich > poor
assert result.lr_p < 0.05

# Independent pooled quantile coding and manual transition counts.
def pooled_class(a):
    cut = np.quantile(a, [1/3, 2/3])
    return np.searchsorted(cut, a, side="left")

classes = pooled_class(values)
neighbor_classes = pooled_class(W @ values)
counts = np.zeros((3, 3, 3))
np.add.at(counts, (neighbor_classes[:, :-1], classes[:, :-1], classes[:, 1:]), 1)
denom = counts.sum(axis=2, keepdims=True)
expected = np.divide(counts, denom, out=np.zeros_like(counts), where=denom != 0)
for lag_class, origin in zip(*np.where(denom[:, :, 0] == 0)):
    expected[lag_class, origin, origin] = 1
np.testing.assert_allclose(np.stack(result.p_conditional), expected, atol=1e-12)
display(result.p_global)""",
            "Remove the 0.35 context bonus. Does the recovered gap persist?",
            "dynamics",
        ),
        "analyze_inequality_over_time": Check(
            "For two equally sized groups with incomes a and b and no within-group spread, the Gini is abs(a-b)/(2*(a+b)).",
            INEQUALITY,
            """truth = np.array([0, 2 / 8, 3 / 10, 4 / 12])
result = gm.analyze_inequality_over_time(df, "y", measures=("gini", "theil"))
np.testing.assert_allclose(result.df["gini"], truth, atol=1e-12)
display(result.df)""",
            "Multiply every income by the same positive number. The Gini and Theil should be unchanged.",
        ),
        "analyze_theil_decomposition": Check(
            "All within-group shares are equal, so within-group Theil is zero and all inequality is between the groups.",
            INEQUALITY,
            """ratios = np.array([[1., 1.], [.5, 1.5], [.4, 1.6], [1/3, 5/3]])
truth = (ratios * np.log(ratios)).mean(axis=1)
result = gm.analyze_theil_decomposition(df, "y", "group")
np.testing.assert_allclose(result.df["theil"], truth, atol=1e-12)
np.testing.assert_allclose(result.df["between"], truth, atol=1e-12)
np.testing.assert_allclose(result.df["within"], 0, atol=1e-12)
display(result.df)""",
            "Make income unequal within group A while keeping its mean fixed. Which component changes?",
        ),
        "analyze_gwr": Check(
            "Plant a local slope that rises from one in the west to two in the east. Local smoothing can attenuate the gradient, so test ordering and a tolerance.",
            LOCAL,
            """result = gm.analyze_gwr(df, "y", ["x"], gdf=gdf, bw=32, tiles=None)
est = result.df.set_index("unit").loc[units, "x_coef"].to_numpy()
rmse = np.sqrt(np.mean((est - truth)**2))
print(f"Local slope RMSE: {rmse:.3f}")
assert est[c >= 6].mean() > est[c <= 1].mean()
assert rmse < 0.35
display(result.figs["x"])""",
            "Try a bigger bandwidth. What happens to the estimated gradient as more distant cells enter each fit?",
        ),
        "analyze_mgwr": Check(
            "Plant an eastward slope gradient. MGWR standardizes x and y, so rescale the planted slope before comparing to the fitted surface.",
            LOCAL,
            """result = gm.analyze_mgwr(df, "y", ["x"], gdf=gdf, max_iter=20, tiles=None)
est = result.df.set_index("unit").loc[units, "x_coef"].to_numpy()
standardized_truth = truth * x.std() / y.std()
rmse = np.sqrt(np.mean((est - standardized_truth)**2))
print(f"Standardized local slope RMSE: {rmse:.3f}")
assert est[c >= 6].mean() > est[c <= 1].mean()
assert rmse < 0.35
display(result.gt_bw)
display(result.figs["x"])""",
            "Make the planted slope constant. Compare which scales MGWR selects and how much variation remains on the map.",
        ),
    }
)

SANDBOX_CHECKS = {
    "learn_spatial_autocorrelation": (
        "Compare a simulated no-dependence case to a strong outcome-lag case. Under permutation, expected I equals -1/(n-1), not exactly zero.",
        "rho=0.9, seed=0",
        """null_i = -1 / (12**2 - 1)
assert abs(s["moran_at_zero"] - null_i) < 0.05
assert s["moran_focal"] > 0.4
assert s["share_significant_focal"] >= 0.9""",
        "Compare the mean at each planted rho. Why is Moran's I a different quantity from rho?",
    ),
    "learn_spatial_weights": (
        "A 12-by-12 lattice has a known mean degree for each contiguity graph. Verify the graph before interpreting Moran's I.",
        "rho=0.6, k=4, seed=0",
        """side = 12
rook = 4 * (side - 1) / side
queen = rook + 4 * (side - 1)**2 / side**2
np.testing.assert_allclose([s["mean_neighbors_rook"], s["mean_neighbors_queen"]], [rook, queen])
assert (result.df["moran_i"] > 0).all()""",
        "Vary k and inspect how the graph and test change while the underlying field stays fixed.",
    ),
    "learn_lisa_clusters": (
        "The sandbox labels planted hot and cold blocks. Recover most of both blocks, allowing some misses and false positives.",
        "seed=0",
        """assert s["sensitivity_hot"] >= 0.60
assert s["sensitivity_cold"] >= 0.60
assert s["false_positive_rate"] <= 3 * s["alpha"]""",
        "Lower the location shift and compare power and false positives. Local tests are not globally error-controlled.",
    ),
    "learn_spatial_spillovers": (
        "Set beta=1, gamma=0.5 and rho=0.5. The true total impact under row-standardized weights is (beta+gamma)/(1-rho)=3.",
        "beta=1, gamma=0.5, rho=0.5, seed=0",
        """assert abs(s["est_total"] - 3.0) < 0.50
assert abs(s["est_direct"] - s["true_direct"]) < 0.20
assert abs(s["est_indirect"] - (3.0 - s["true_direct"])) < 0.40
# The bars span the 1 - alpha interval: norm.ppf(0.975) standard errors by default
# (alpha=0.05), norm.ppf(0.95) with alpha=0.10.
from scipy.stats import norm

np.testing.assert_allclose(result.fig.data[0].error_y.array, norm.ppf(0.975) * result.df["se"])
ninety = gm.learn_spatial_spillovers(beta=1, gamma=0.5, rho=0.5, seed=0, alpha=0.10)
np.testing.assert_allclose(ninety.fig.data[0].error_y.array, norm.ppf(0.95) * ninety.df["se"])""",
        "Set gamma to zero and infer what sign you expect for the indirect impact before rerunning.",
    ),
    "learn_omitted_spatial_lag": (
        "Plant beta=1 and rho=0.7 and compare the misspecified OLS slope to the spatial lag estimate in this seeded design.",
        "beta=1, rho=0.7, seed=0",
        """assert abs(s["sar_beta"] - 1) < abs(s["ols_coef"] - 1)
assert abs(s["sar_rho"] - 0.7) < 0.20""",
        "Change rho and compare the model estimates. This simulation does not prove OLS bias has the same sign in other designs.",
    ),
    "learn_spatial_panel_effects": (
        "Plant rho=0.4 and beta=1 with common period shocks. Under row-standardized weights the true total impact is beta/(1-rho)=1/0.6. Two-way effects should recover it; unit effects alone overstate rho.",
        "seed=0",
        """assert abs(s["true_total"] - 1 / 0.6) < 1e-12
assert s["rho_ind"] > s["rho"] + 0.2
assert abs(s["rho_both"] - 0.4) < 0.1
assert abs(s["total_both"] - s["true_total"]) < 0.3
# The bars span the 1 - alpha interval: norm.ppf(0.975) standard errors by default.
from scipy.stats import norm

for bar in result.fig.data[:2]:
    se = result.df.loc[result.df["effects"] == bar.name, "se"]
    np.testing.assert_allclose(bar.error_y.array, norm.ppf(0.975) * se)""",
        "Set time_shock_sd to zero and predict whether the unit-effects-only rho is still biased.",
    ),
    "learn_beta_convergence": (
        "The planted growth-on-initial slope is -0.02. Its corresponding constant-adjustment annual speed over five years is -log(1 - 5 * 0.02)/5.",
        "convergence_rate=0.02, seed=0",
        """assert abs(s["est_beta"] + 0.02) < 0.002
assert abs(s["speed"] + np.log(1 - 5 * 0.02) / 5) < 0.002""",
        "Change the planted slope while leaving the horizon fixed. Compare movements in the slope and the implied speed.",
    ),
    "learn_sigma_convergence": (
        "Plant a dispersion multiplier of 0.93 per year. The true log standard-deviation trend is log(0.93).",
        "rho=0.93, seed=0",
        """np.testing.assert_allclose(s["std_slope"], np.log(0.93), atol=0.001)
assert s["std_slope"] < 0""",
        "Set rho closer to 1 to see a weaker contraction in the plotted paths.",
    ),
    "learn_convergence_clubs": (
        "Plant steady states at 10 and 9. The global test should reject and at least 90% of units should join the correct group.",
        "levels=(10.0, 9.0), seed=0",
        """assert s["detected_clubs"] == 2
assert s["accuracy"] >= 0.90
assert s["converged"] == 0""",
        "Move the steady states closer and inspect how many clubs are detected.",
    ),
    "learn_markov_chains": (
        "Pass an explicit three-state transition matrix. Compare recovery of both the transition probabilities and the long-run distribution.",
        "p=((0.85, 0.12, 0.03), (0.10, 0.82, 0.08), (0.03, 0.12, 0.85)), n_units=200, seed=0",
        """assert s["max_abs_error"] <= 0.10
assert s["ergodic_l1_error"] <= 0.15
assert abs(s["mean_persistence_est"] - np.mean([0.85, 0.82, 0.85])) < 0.05""",
        "Make the diagonal probabilities larger while preserving row sums. Which mobility measures change?",
    ),
    "learn_spatial_markov": (
        "Contrast a planted neighbor-dependent mechanism with a null mechanism under the same seed.",
        "contextual=0.25, seed=0",
        """null = gm.learn_spatial_markov(contextual=0.0, seed=0).summary
assert s["lr_p"] < 0.05 < null["lr_p"]
assert s["up_prob_rich_nbrs"] > s["up_prob_poor_nbrs"]""",
        "Change the seed. A single null realization can reject even when the test is working.",
    ),
    "learn_theil_decomposition": (
        "With a zero gap between equal-size groups, the between-group Theil contribution should be essentially zero. Increasing the gap should raise its share.",
        "gaps=(0.0, 0.5, 1.0), jitter=0.0, seed=0",
        """share = result.df["between_share_est"].to_numpy()
assert share[0] < 0.05
assert (np.diff(share) > 0).all()
assert s["max_abs_share_error"] < 0.02""",
        "Change the within-group spread while holding the between-group gaps fixed.",
    ),
}
for name, (lesson, args, assertions, experiment) in SANDBOX_CHECKS.items():
    CHECKS[name] = Check(
        lesson,
        "# The sandbox simulates its input internally. Seed 0 makes the experiment repeatable.\nimport numpy as np",
        f"result = gm.{name}({args})\ns = result.summary\n{assertions}\ndisplay(result.df.head())\ndisplay(result.fig)",
        experiment,
        "dynamics" if name in {"learn_markov_chains", "learn_spatial_markov"} else "",
    )

TINY = """\
import pandas as pd

df = pd.DataFrame({"region_id": ["A", "B", "A", "B"],
                   "year": [2000, 2000, 2001, 2001],
                   "income": [12.2, 18.4, 14.3, 21.1]})
"""

CHECKS.update(
    {
        "read_gdf": Check(
            "Make a tiny geometry file and verify the feature count, ID order, CRS and coordinates survive the public reader.",
            GRID,
            """from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as tmp:
    path = Path(tmp) / "demo.geojson"
    gdf.iloc[:4].to_file(path, driver="GeoJSON")
    recovered = gm.read_gdf(path, entity="unit")
assert recovered["unit"].tolist() == units[:4]
assert recovered.crs == gdf.crs
np.testing.assert_allclose(recovered.total_bounds, [0, 0, 4000, 1000])
display(recovered)""",
            "Duplicate an ID in the file and see why the reader rejects an ambiguous join key.",
        ),
        "make_weights": Check(
            "On the constructed grid, exact rook and queen neighbors are known for the southwest corner.",
            GRID,
            """rook = gm.make_weights(gdf, method="rook", entity="unit")
queen = gm.make_weights(gdf, method="queen", entity="unit")
assert set(rook.neighbors[units[0]]) == {units[1], units[side]}
assert set(queen.neighbors[units[0]]) == {units[1], units[side], units[side + 1]}
np.testing.assert_allclose(queen.weights[units[0]], [1/3] * 3)
print("Corner neighbors:", rook.neighbors[units[0]], queen.neighbors[units[0]])""",
            "Inspect a center square and count the touching edges and corners before printing its neighbors.",
        ),
        "set_panel": Check(
            "Declaring panel metadata should leave the data values unchanged.",
            TINY,
            """original = df.copy()
out = gm.set_panel(df, entity="region_id", time="year")
assert gm.resolve_panel(out) == ("region_id", "year")
pd.testing.assert_frame_equal(out, original)
display(out)""",
            "Change the column names and declare the new keys explicitly.",
        ),
        "resolve_panel": Check(
            "Explicit keys should override the keys stored in the dataset metadata.",
            TINY
            + '\ndf["alternate"] = df["region_id"].str.lower()\ndf = gm.set_panel(df, entity="region_id", time="year")',
            """assert gm.resolve_panel(df) == ("region_id", "year")
assert gm.resolve_panel(df, entity="alternate", time="year") == ("alternate", "year")
print("The explicit region ID wins without changing the stored declaration.")""",
            "Pass a nonexistent explicit key and examine the validation error.",
        ),
        "set_labels": Check(
            "A display label must not rename the actual data column.",
            TINY,
            """labeled = gm.set_labels(df, {"income": "Real income per person"})
assert gm.resolve_label(labeled, "income") == "Real income per person"
assert "income" in labeled.columns and "Real income per person" not in labeled.columns
display(labeled)""",
            "Give the same column two different display labels in successive calls.",
        ),
        "resolve_label": Check(
            "An explicit label wins over a saved label; a variable with no label falls back to its name.",
            TINY + '\ndf = gm.set_labels(df, {"income": "Real income"})',
            """assert gm.resolve_label(df, "income") == "Real income"
assert gm.resolve_label(df, "income", label="PPP income") == "PPP income"
assert gm.resolve_label(df, "year") == "year"
print("All three precedence rules match the expected answers.")""",
            "Try resolving a label for a model term that is not a column in the data.",
        ),
        "set_roles": Check(
            "Declare y and x as the model defaults. Confirm that the model called without names uses those defaults and recovers the planted slope.",
            SPATIAL
            + """
y = 2 + 1.75 * x + rng.normal(scale=0.02, size=len(x))
df = gm.set_panel(pd.DataFrame({"unit": units, "year": 2000, "x": x, "y": y}),
                  entity="unit", time="year")
""",
            """df = gm.set_roles(df, outcome="y", covariates=["x"])
model = gm.analyze_spatial_model(df, gdf=gdf, w=w, model="ols")
slope = model.df.set_index("term").loc["x", "estimate"]
assert abs(slope - 1.75) < 0.03
display(model.df)""",
            "Pass outcome and covariates explicitly to see how a call can override the saved defaults.",
        ),
        "build_data_dict": Check(
            "The data dictionary must identify the declared entity and time keys and must not guess an analytical outcome.",
            TINY,
            """dictionary = gm.build_data_dict(df, entity="region_id", time="year")
assert dictionary["var_name"].tolist() == list(df.columns)
types = dictionary.set_index("var_name")["type"]
assert types.loc["region_id"] == "entity" and types.loc["year"] == "time"
assert "outcome" not in set(dictionary["role"])
display(dictionary)""",
            "Scale up the example or vary factor_cutoff and see when low-cardinality numbers are classified as factors.",
        ),
        "set_palette": Check(
            "The package-wide palette can change without changing the data. Always restore the initial setting after a temporary change.",
            "prior = gm.get_palette()",
            """try:
    gm.set_palette("colorblind")
    assert gm.get_palette() == "colorblind"
    gm.set_palette("default")
    assert gm.get_palette() == "default"
finally:
    gm.set_palette(prior)
assert gm.get_palette() == prior""",
            "Make the same plot before and after a palette change and compare its legend, not its estimates.",
        ),
        "get_palette": Check(
            "The getter returns the selected name on repeated calls without resetting it.",
            "prior = gm.get_palette()",
            """try:
    gm.set_palette("colorblind")
    assert gm.get_palette() == gm.get_palette() == "colorblind"
finally:
    gm.set_palette(prior)
print("Restored:", gm.get_palette())""",
            "Run this after another palette notebook and make sure the prior setting is restored.",
        ),
        "set_theme": Check(
            "The theme changes how figures look, never what they show: the same map has identical data in both themes, and only its backgrounds and neutral class differ.",
            HOT,
            """prior = gm.get_theme()
try:
    gm.set_theme("light")
    light = gm.explore_lisa_cluster_map(df, "y", gdf=gdf, w=w, permutations=99, seed=1, panels="map")
    gm.set_theme("dark")
    assert gm.get_theme() == "dark"
    dark = gm.explore_lisa_cluster_map(df, "y", gdf=gdf, w=w, permutations=99, seed=1, panels="map")
finally:
    gm.set_theme(prior)
assert gm.get_theme() == prior
assert light.df.equals(dark.df)
assert light.fig.layout.paper_bgcolor in (None, "white", "#fff", "#ffffff")
assert dark.fig.layout.template.layout.paper_bgcolor == "#0f2140"
ns = {t.name: t for t in dark.fig.data}["Not significant"]
assert ns.colorscale[0][1] == "#3b4a63"
print("Same clusters in both themes:", light.df["cluster"].value_counts().to_dict())""",
            "Pass theme='dark' to one call while the package-wide theme is light, then check get_theme() afterwards.",
        ),
        "get_theme": Check(
            "The getter reports the package-wide theme and is unaffected by a per-call theme= override.",
            HOT,
            """prior = gm.get_theme()
try:
    gm.set_theme("light")
    gm.explore_lisa_cluster_map(df, "y", gdf=gdf, w=w, permutations=99, theme="dark")
    assert gm.get_theme() == "light"
finally:
    gm.set_theme(prior)
print("Restored:", gm.get_theme())""",
            "Call set_theme('dark') first and confirm the getter follows it.",
        ),
        "explain": Check(
            "Concept explainers require no dataset. Verify the known key returns the corresponding structured teaching text.",
            "",
            """from IPython.display import Markdown

entry = gm.explain("beta_convergence")
assert entry.topic == "beta_convergence"
assert entry.what and entry.when_to_use
assert entry.title in entry.to_markdown()
display(Markdown(entry.to_markdown()))""",
            "Open sigma_convergence and explain in your own words how the two concepts differ.",
        ),
        "list_topics": Check(
            "The returned teaching registry needs no data. Check its order, uniqueness, and that its advertised entries resolve.",
            "",
            """topics = gm.list_topics()
assert list(topics) == sorted(set(topics))
assert {"beta_convergence", "sigma_convergence"} <= set(topics)
assert all(gm.explain(key).topic == key for key in topics)
print(topics[:8])""",
            "Filter for topics that mention spatial dependence and make a reading list.",
        ),
    }
)

# Loaders expose pinned case-study data, not a simulated estimator. Verify their
# published data contracts against fixed invariants and independent identities.
LOADER_CHECKS = {
    "load_india": ("", "statedist", 520, 3120, [1996, 1999, 2000, 2004, 2005, 2010]),
    "load_india_states": ("", "region", 32, 32, [1992]),
    "load_bolivia": ("", "gid", 112, 1177, list(range(2012, 2023))),
    "load_bolivia343": ("", "geo_id", 343, 3773, list(range(2012, 2023))),
    "load_bolivia_departments": ("", "gid", 9, 99, list(range(2012, 2023))),
    "load_bolivia_grid": ("", "cell", 1603, 17633, list(range(2012, 2023))),
}
LOADER_IDENTITIES = {
    "load_india": """assert panel["statedist"].nunique() == 520
assert panel.groupby("statedist").size().eq(6).all()
# Lights per person exist only at the paper's endpoints, and reproduce its growth rate.
per_capita = panel.dropna(subset=["ntl_pc"])
assert sorted(per_capita["year"].unique().tolist()) == [1996, 2010]
first = panel[panel["year"] == 1996].set_index("statedist")
np.testing.assert_allclose(np.log(first["ntl_pc"]), first["log_ntl_pc_1996"], atol=1e-5)
growth = gm.growth_cross_section(panel, "ntl_pc", entity="statedist", time="year")
np.testing.assert_allclose(
    growth.set_index("statedist").loc[first.index, "growth"], first["growth_ntl_pc_9610"], atol=1e-12
)""",
    "load_india_states": """np.testing.assert_allclose(np.log(panel["ntl_pc"]), panel["log_ntl_pc"], atol=1e-5)""",
    "load_bolivia": """assert panel["gid"].nunique() == 107
np.testing.assert_allclose(np.log(panel["gdppc"]), panel["ln_gdppc"], atol=1e-8)""",
    "load_bolivia343": """assert panel.groupby("geo_id").size().eq(11).all()
covered = panel.dropna(subset=["gdp_pwt", "gdppc"])
np.testing.assert_allclose(covered["gdp_pwt"] * 1e6 / covered["pop_ine"], covered["gdppc"])""",
    "load_bolivia_departments": """assert panel.groupby("gid").size().eq(11).all()
np.testing.assert_allclose(np.log(panel["gdppc"]), panel["ln_gdppc"], atol=1e-8)""",
    "load_bolivia_grid": """assert panel.groupby("cell").size().eq(11).all()
# The loader leaves the logarithm undefined for nonpositive GDP per person.
positive = panel["gdppc"].gt(0)
assert panel.loc[~positive, "ln_gdppc"].isna().all()
np.testing.assert_allclose(np.log(panel.loc[positive, "gdppc"]), panel.loc[positive, "ln_gdppc"], atol=1e-8)""",
}
for name, (args, key, units_n, rows_n, periods) in LOADER_CHECKS.items():
    CHECKS[name] = Check(
        f"This public loader does not estimate an unknown parameter. Check its pinned case study: {units_n:,} geographic units and {rows_n:,} observation rows.",
        "import numpy as np",
        f'''geometry, panel, dictionary = gm.data.{name}({args})
assert len(geometry) == geometry["{key}"].nunique() == {units_n}
assert geometry.crs.to_epsg() == 4326
assert len(panel) == {rows_n}
assert sorted(panel["year"].unique().tolist()) == {periods!r}
assert not panel.duplicated(["{key}", "year"]).any()
assert set(panel["{key}"]) <= set(geometry["{key}"])
assert dictionary["var_name"].tolist() == panel.columns.tolist()
{LOADER_IDENTITIES[name]}
display(panel.head())''',
        "Explain how the geometry count, panel row count, and number of periods differ. A data-contract check does not validate the underlying economic measure.",
    )

CHECKS.update(
    {
        "load_cigarettes": Check(
            "This loader does not estimate an unknown parameter. Check the pinned panel: 46 states over 30 years, a symmetric contiguity graph, and row-standardized weights.",
            "import numpy as np",
            """weights, panel, dictionary = gm.data.load_cigarettes()
dense, _ = weights.full()
assert weights.n == 46 and len(panel) == 1380
assert sorted(panel["year"].unique().tolist()) == list(range(1963, 1993))
assert panel.groupby("state").size().eq(30).all()
assert ((dense > 0) == (dense > 0).T).all()
np.testing.assert_allclose(dense.sum(axis=1), 1.0)
assert set(weights.neighbors["CA"]) == {"AZ", "NV"}  # Oregon is not in the panel
assert dictionary["var_name"].tolist() == panel.columns.tolist()
display(panel.head())""",
            "Find the states with a single neighbor. Which missing states (Colorado, North Carolina, Oregon) explain them?",
        ),
        "load_india_raw": Check(
            "The pinned raw data retain 520 rows and the wide annual columns. Check that reshaping preserves a specified source value.",
            "import numpy as np",
            """geometry, raw = gm.data.load_india_raw()
assert geometry.shape == (520, 25)
assert raw.shape == (520, 341)
assert geometry.crs.to_epsg() == 4326
_, long, _ = gm.data.load_india()
source = raw.assign(statedist=raw["statedist"].astype(str)).set_index("statedist")
target = long[long["year"] == 1996].set_index("statedist")
np.testing.assert_allclose(source.loc[target.index, "t1996_1996_rcr_snd"], target["ntl_total"])
display(raw[["statedist", "t1996_1996_rcr_snd"]].head())""",
            "Repeat with the urban 1996 source variable and its corresponding long-panel column.",
        ),
        "load_bolivia_raw": Check(
            "Check the raw national file: one polygon and 11 yearly rows. Unlike the modeled loaders, the raw API returns the table first.",
            "",
            """table, geometry = gm.data.load_bolivia_raw(level="adm0")
assert len(geometry) == 1 and geometry.crs.to_epsg() == 4326
assert len(table) == 11
assert sorted(table["year"].unique().tolist()) == list(range(2012, 2023))
display(table.head())""",
            "Switch to level='grid' and predict which count changes and which year coverage should stay the same.",
        ),
        "load_bolivia_harmonized": Check(
            "Nested geographic aggregation must preserve each year's allocated GDP and population totals. GDP per capita is a ratio of totals, not a simple mean of municipal ratios.",
            "import numpy as np",
            """geom1, adm1, _ = gm.data.load_bolivia_harmonized("adm1")
geom2, adm2, _ = gm.data.load_bolivia_harmonized("adm2")
geom3, adm3, _ = gm.data.load_bolivia_harmonized("adm3")
assert [len(geom1), len(geom2), len(geom3)] == [9, 113, 343]
columns = ["gdp_pwt", "pop_ine"]
municipal = adm3.groupby("year")[columns].sum()
for panel in (adm1, adm2):
    np.testing.assert_allclose(panel.groupby("year")[columns].sum(), municipal, rtol=1e-9)
covered = adm2.dropna(subset=["gdp_pwt", "gdppc"])
np.testing.assert_allclose(covered["gdp_pwt"] * 1e6 / covered["pop_ine"], covered["gdppc"])
display(municipal)""",
            "Compare a population-weighted average of municipal GDP per capita with the ratio of aggregated totals.",
        ),
        "clear_cache": Check(
            "A temporary cache contains a planted file. Clearing it must remove the cache, but leave an adjacent file alone.",
            """import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory""",
            """with TemporaryDirectory() as tmp:
    root = Path(tmp)
    cache = root / "cache"
    cache.mkdir()
    (cache / "cached.txt").write_text("fixture")
    separate = root / "do-not-delete.txt"
    separate.write_text("keep me")
    subprocess.run(
        [sys.executable, "-c", "from geometrics.data import clear_cache; clear_cache()"],
        env={**os.environ, "GEOMETRICS_DATA_DIR": str(cache)}, check=True,
    )
    assert not cache.exists()
    assert separate.read_text() == "keep me"
print("Only the temporary test cache was removed.")""",
            "Run the notebook again; it uses a fresh temporary directory each time.",
        ),
    }
)

for launcher in ["ExploreApp", "AnalyzeApp", "LearnApp"]:
    CHECKS[launcher] = Check(
        "A Colab dry run should build the requested Streamlit command without starting a server. This checks the launcher contract, not browser rendering.",
        f"""from unittest.mock import patch
from geometrics.streamlit_app import {launcher}

port = 8612""",
        f"""with patch("geometrics.streamlit_app.subprocess.Popen") as start_server:
    command = {launcher}(run=False, port=port, headless=True)
    start_server.assert_not_called()
assert command[1:4] == ["-m", "streamlit", "run"]
assert command[command.index("--server.port") + 1] == str(port)
assert command[command.index("--server.headless") + 1] == "true"
print(command)""",
        "Change the port and predict which element of the command changes.",
        "streamlit",
    )
