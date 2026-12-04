"""Consolidate the xsmle parity run into compact test fixtures.

Run ``tests/fixtures/xsmle/xsmle_parity.do`` (and ``xsmle_vce_extra.do``) in Stata from
``other/`` first; they write one small CSV per estimation into
``other/xsmle_parity_out``. This script folds those files into a handful of long CSVs
under ``tests/fixtures/xsmle``:

* ``runs.csv``: run name, Stata return code and ``e(converged)``;
* ``estimates.csv``: ``run, eq, term, b, se`` for every coefficient and impact row;
* ``scalars.csv``: ``run, name, value`` for the ``e()`` scalars;
* ``alpha.csv``: ``run, id, alpha`` for the recovered unit fixed effects;
* ``vcov.csv``: ``run, row, col, value`` for the runs whose full ``e(V)`` is tested;
* ``wald.csv``: the SDM ``test``/``testnl`` statistics;
* the data panels and weights (edge lists ``row_id, col_id, weight``) used by the runs;
* ``xsmle_parity.log`` and ``xsmle_vce_extra.log``: the Stata logs, with the banner
  (licence and serial number) removed and local paths replaced by ``<path>``.

Usage::

    uv run python tools/build_xsmle_fixtures.py [--source other/xsmle_parity_out]
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "tests" / "fixtures" / "xsmle"

#: Runs whose full variance matrix is kept (Wald-test and vcov parity).
VCOV_RUNS = (
    "cig_sar_ind",
    "cig_sdm_ind",
    "cig_sdm_both",
    "cig_sdm_both_leeyu",
    "cig_sar_ind_dlag2",
    "cig_sdm_ind_dlag3",
    "sim2_dsdm_dlag3_dm",
    "sim2_dsar_dlag3_dm",
)

#: Data and weights files copied verbatim (absent files are skipped).
DATA_FILES = (
    "cig_data.csv",
    "cig_W_binary.csv",
    "el_data.csv",
    "el_W.csv",
    "ws_data.csv",
    "ws_W_binary.csv",
    "sim1_data.csv",
    "sim1_W.csv",
    "sim2_data.csv",
    "sim2_W.csv",
)


def _strip(frame: pd.DataFrame) -> pd.DataFrame:
    """Strip the padding Stata's ``%21.15g`` export leaves around strings."""
    for col in frame.columns:
        if frame[col].dtype == object:
            frame[col] = frame[col].astype(str).str.strip()
    return frame


_PATH = re.compile(r"(/Users|/home|[A-Z]:\\Users)[^\s\"']*(?: Support)?[^\s\"']*")


def scrub_log(src: Path, dst: Path) -> None:
    """Copy a Stata log without its banner (licence details) and local paths.

    Stata batch logs open with a banner naming the licensee and serial number. The
    copy starts at the first command line (``". "``), and absolute user paths become
    ``<path>``.
    """
    lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
    first = next((i for i, line in enumerate(lines) if line.startswith(". ")), 0)
    body = [_PATH.sub("<path>", line) for line in lines[first:]]
    leaked = [line for line in body if "Serial number" in line or "Licensed to" in line]
    if leaked:
        raise SystemExit(f"{src.name}: licence details survived scrubbing")
    header = (
        f"(Stata banner removed; local paths replaced by <path>. Source: {src.name})"
    )
    dst.write_text("\n".join([header, *body]) + "\n", encoding="utf-8")


def build(source: Path) -> None:
    """Write the consolidated fixtures from the Stata output folder ``source``."""
    DEST.mkdir(parents=True, exist_ok=True)
    runs = _strip(pd.read_csv(source / "runs.csv"))
    runs.to_csv(DEST / "runs.csv", index=False)

    est, scal, alpha, vcov = [], [], [], []
    for run in runs["name"]:
        bfile = source / f"{run}_b.csv"
        if bfile.exists():
            b = _strip(pd.read_csv(bfile))
            est.append(b.assign(run=run)[["run", "eq", "term", "b", "se"]])
        sfile = source / f"{run}_scalars.csv"
        if sfile.exists():
            s = _strip(pd.read_csv(sfile, dtype=str))
            s["value"] = pd.to_numeric(s["value"].replace({".": None, "": None}))
            scal.append(s.assign(run=run)[["run", "name", "value"]])
        afile = source / f"{run}_alpha.csv"
        if afile.exists():
            a = pd.read_csv(afile)
            alpha.append(
                pd.DataFrame({"run": run, "id": a.iloc[:, 0], "alpha": a["alpha"]})
            )
        vfile = source / f"{run}_V.csv"
        if run in VCOV_RUNS and vfile.exists():
            v = _strip(pd.read_csv(vfile))
            rows = (v["eq"] + ":" + v["term"]).tolist()
            for i, row in enumerate(rows):
                for col in v.columns[2:]:
                    vcov.append((run, row, col, float(v.iloc[i][col])))

    extra = source / "vce_extra.csv"
    if extra.exists():
        est.append(pd.read_csv(extra)[["run", "eq", "term", "b", "se"]])
    extra_s = source / "vce_extra_scalars.csv"
    if extra_s.exists():
        scal.append(pd.read_csv(extra_s)[["run", "name", "value"]])

    pd.concat(est, ignore_index=True).to_csv(DEST / "estimates.csv", index=False)
    pd.concat(scal, ignore_index=True).to_csv(DEST / "scalars.csv", index=False)
    if alpha:
        pd.concat(alpha, ignore_index=True).to_csv(DEST / "alpha.csv", index=False)
    pd.DataFrame(vcov, columns=["run", "row", "col", "value"]).to_csv(
        DEST / "vcov.csv", index=False
    )

    wald = []
    for wfile in sorted(source.glob("cig_wald_*.csv")):
        w = _strip(pd.read_csv(wfile))
        wald.append(w.assign(name=wfile.stem)[["name", "chi2", "df", "p"]])
    if wald:
        pd.concat(wald, ignore_index=True).to_csv(DEST / "wald.csv", index=False)

    for name in DATA_FILES:
        if (source / name).exists():
            shutil.copyfile(source / name, DEST / name)
    for log in ("xsmle_parity.log", "xsmle_vce_extra.log"):
        for candidate in (source / log, source.parent / log):
            if candidate.exists():
                scrub_log(candidate, DEST / log)
                break
    print(f"wrote fixtures for {len(runs)} runs to {DEST}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / "other" / "xsmle_parity_out",
        help="folder written by the Stata do-files",
    )
    build(parser.parse_args().source)


if __name__ == "__main__":
    main()
