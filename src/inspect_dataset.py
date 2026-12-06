#!/usr/bin/env python
r"""
inspect_routerbench.py

Produce a VERIFIED schema, coverage and data-quality report for a RouterBench
pickle file.

Design rules (deliberate):
  * Nothing is assumed from a column's name. Every number in the output is
    computed from the loaded DataFrame, and every structural claim is printed
    next to the evidence for it.
  * The documented RouterBench layout is a "wide" frame:
        sample_id, prompt, eval_name
        {model}, {model}|model_response, {model}|total_cost   (per model)
        oracle_model_to_route_to
    The script discovers that layout instead of hard-coding it, so it still
    works (and tells you) if the real file differs.
  * The oracle column is RE-DERIVED from the model columns and compared with
    the stored one. That is the only way to know what the oracle actually is.

Usage (PowerShell, from the repo root):
    .\.venv\Scripts\Activate.ps1
    python .\src\inspect_routerbench.py

Optional:
    python .\src\inspect_routerbench.py --path data\raw\routerbench\routerbench_0shot.pkl
    python .\src\inspect_routerbench.py --samples 5 --complete-case

Outputs:
    docs/routerbench_analysis.md     auto-generated findings section
    data/processed/schema_report.json
    stdout                           same content, for the terminal
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Field-name aliases. RouterBench's own convertors write "model_response"
# and "total_cost"; "performance" appears in the long-format results. We
# collect several spellings so the script does not depend on one of them.
# --------------------------------------------------------------------------
SCORE_FIELDS = ("performance", "score", "accuracy")
RESPONSE_FIELDS = ("model_response", "response")
COST_FIELDS = ("total_cost", "cost")

MANUAL_BEGIN = "<!-- BEGIN MANUAL NOTES -->"
MANUAL_END = "<!-- END MANUAL NOTES -->"


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def human_bytes(n: float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} GB"


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def short(value: Any, limit: int = 120) -> str:
    """Single-line, length-limited repr, safe for a markdown table cell."""
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        value = value.item()
    if isinstance(value, str):
        s = value.replace("\r", "").replace("\n", "\\n")
    else:
        s = repr(value)
    s = s.replace("|", "\\|")
    return s[:limit] + ("..." if len(s) > limit else "")


def _cell(value: Any, limit: int = 80) -> str:
    if isinstance(value, float):
        if np.isnan(value):
            return "NaN"
        return f"{value:.6g}"
    if value is None:
        return ""
    return short(value, limit)


def safe_nunique(series: pd.Series) -> int:
    """nunique that survives unhashable objects (dicts/lists in a column)."""
    try:
        return int(series.nunique(dropna=True))
    except TypeError:
        seen = {repr(v) for v in series.tolist()}
        return len(seen)


class Report:
    """Accumulates markdown, echoing to the terminal as it goes."""

    def __init__(self, echo: bool = True) -> None:
        self.lines: list[str] = []
        self.echo = echo

    def add(self, text: str = "") -> None:
        self.lines.append(text)
        if self.echo:
            print(text)

    def h1(self, t: str) -> None:
        self.add(f"# {t}")
        self.add()

    def h2(self, t: str) -> None:
        self.add(f"## {t}")
        self.add()

    def h3(self, t: str) -> None:
        self.add(f"### {t}")
        self.add()

    def p(self, t: str = "") -> None:
        self.add(t)
        self.add()

    def bullets(self, items) -> None:
        for it in items:
            self.add(f"- {it}")
        self.add()

    def table(self, headers, rows) -> None:
        self.add("| " + " | ".join(str(h) for h in headers) + " |")
        self.add("|" + "|".join("---" for _ in headers) + "|")
        for r in rows:
            self.add("| " + " | ".join(_cell(c) for c in r) + " |")
        self.add()

    def text(self) -> str:
        return "\n".join(self.lines).rstrip() + "\n"


# --------------------------------------------------------------------------
# Context: the discovered structure of the frame
# --------------------------------------------------------------------------
class Context:
    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df
        self.facts: dict[str, Any] = {}

        # Stem -> {field_name: column}. RouterBench separates a model's fields
        # with "|", e.g. "gpt-4|total_cost" has stem "gpt-4", field "total_cost".
        self.stems: dict[str, dict[str, str]] = {}
        for col in df.columns:
            if "|" in col:
                stem, _, field = col.partition("|")
                self.stems.setdefault(stem, {})[field] = col

        # A model is any stem that owns at least one suffixed column, plus any
        # bare column that has a score field available under its own name.
        self.models: list[str] = sorted(self.stems)

        # roles[model] = {"score": col|None, "response": col|None, "cost": col|None}
        self.roles: dict[str, dict[str, str | None]] = {}
        for m in self.models:
            g = self.stems[m]
            score = next((g[f] for f in SCORE_FIELDS if f in g), None)
            if score is None and m in df.columns:
                score = m
            self.roles[m] = {
                "score": score,
                "response": next((g[f] for f in RESPONSE_FIELDS if f in g), None),
                "cost": next((g[f] for f in COST_FIELDS if f in g), None),
            }

        # Core columns, detected not assumed.
        self.col_prompt = self._first(["prompt", "question", "input"])
        self.col_sample_id = self._first(["sample_id", "id", "sampleid"])
        self.col_eval = self._first(["eval_name", "eval", "task", "source"])
        self.col_oracle = next(
            (c for c in df.columns if "oracle" in c.lower()), None
        )

    def _first(self, names) -> str | None:
        for n in names:
            if n in self.df.columns:
                return n
        return None

    # Convenience accessors -------------------------------------------------
    def score_cols(self) -> dict[str, str]:
        return {m: r["score"] for m, r in self.roles.items() if r["score"]}

    def cost_cols(self) -> dict[str, str]:
        return {m: r["cost"] for m, r in self.roles.items() if r["cost"]}

    def response_cols(self) -> dict[str, str]:
        return {m: r["response"] for m, r in self.roles.items() if r["response"]}

    def perf_frame(self) -> pd.DataFrame:
        return pd.DataFrame({m: self.df[c] for m, c in self.score_cols().items()})

    def cost_frame(self) -> pd.DataFrame:
        return pd.DataFrame({m: self.df[c] for m, c in self.cost_cols().items()})


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------
def report_identity(rep: Report, path: Path) -> dict[str, Any]:
    rep.h2("1. File identity")
    rep.p(
        "Pinning the exact bytes you analysed matters: if the file is ever "
        "replaced or re-downloaded, the hash changes and every number below "
        "becomes non-reproducible."
    )
    size = path.stat().st_size
    digest = sha256_of(path)
    rep.table(
        ["property", "value"],
        [
            ("path", str(path.resolve())),
            ("size_bytes", size),
            ("size_human", human_bytes(size)),
            ("sha256", digest),
        ],
    )
    return {"path": str(path.resolve()), "size_bytes": size, "sha256": digest}


def report_shape(rep: Report, df: pd.DataFrame) -> dict[str, Any]:
    rep.h2("2. Container and shape")
    rep.table(
        ["property", "value"],
        [
            ("python_type", type(df).__name__),
            ("n_rows", df.shape[0]),
            ("n_columns", df.shape[1]),
            ("index_type", type(df.index).__name__),
            ("index_name", df.index.name),
            ("index_unique", bool(df.index.is_unique)),
            ("approx_memory", human_bytes(df.memory_usage(deep=True).sum())),
        ],
    )
    rep.p(
        "A non-unique index is a problem for row-wise evaluation joins, and a "
        "row count that differs from the documented 36,497 means you are not "
        "looking at the file you think you are."
    )
    return {"n_rows": int(df.shape[0]), "n_columns": int(df.shape[1])}


def report_columns(rep: Report, df: pd.DataFrame) -> None:
    rep.h2("3. Complete column inventory")
    rep.p(
        "This is the whole schema, one row per column. dtypes tell you how "
        "pandas parsed the pickled objects; `n_unique` tells you whether a "
        "column is a constant, a small label set, or per-row data; `example` "
        "shows what a value actually looks like (truncated)."
    )
    rows = []
    for col in df.columns:
        s = df[col]
        rows.append(
            (
                col,
                str(s.dtype),
                int(s.notna().sum()),
                round(100.0 * s.isna().mean(), 2),
                safe_nunique(s),
                short(s.dropna().iloc[0], 70) if s.notna(
                ).any() else "<all NaN>",
            )
        )
    rep.table(
        ["column", "dtype", "non_null", "null_pct", "n_unique", "example"],
        rows,
    )


def report_roles(rep: Report, ctx: Context) -> None:
    rep.h2("4. Discovered model dimension")
    rep.p(
        "RouterBench stores models in a wide layout: one column per model for "
        "the performance score, plus `|model_response` and `|total_cost` "
        "companions. The script infers the model list from the `|` suffixes "
        "and then checks that a matching score column exists. If this section "
        "looks wrong, every later section is wrong too -- so read it first."
    )
    if not ctx.models:
        rep.p(
            "WARNING: no `|`-suffixed columns were found. That means the file "
            "does not use the wide layout this script expects (it may store "
            "models in nested dicts, or in a long format with one row per "
            "model/prompt pair). Sections 5-9 are skipped; inspect Section 3 "
            "for the real structure before going further."
        )
        return

    rep.table(["model", "score column", "response column", "cost column"],
              [(m, r["score"] or "<missing>", r["response"] or "<missing>",
                r["cost"] or "<missing>") for m, r in ctx.roles.items()])
    rep.p(
        f"Detected {len(ctx.models)} candidate models. A model missing its "
        "score, response or cost column cannot participate in every "
        "comparison, which is a coverage question (Section 6), not a bug."
    )


def report_scores(rep: Report, ctx: Context) -> None:
    scores = ctx.score_cols()
    if not scores:
        return
    rep.h2("5. What a performance score actually is")
    rep.p(
        "Before comparing models you need to know the scale. Binary 0/1 "
        "accuracy, fractional partial credit, and normalized scores are not "
        "interchangeable: averaging them means different things, and a 1% "
        "quality gap means different things in each."
    )
    rows = []
    binary_flags = {}
    for m, c in scores.items():
        s = pd.to_numeric(ctx.df[c], errors="coerce")
        vals = set(np.unique(s.dropna().to_numpy()))
        is_binary = vals.issubset({0.0, 1.0}) if vals else None
        binary_flags[m] = is_binary
        rows.append(
            (
                m,
                str(s.dtype),
                int(s.notna().sum()),
                round(float(s.min()), 4) if s.notna().any() else None,
                round(float(s.max()), 4) if s.notna().any() else None,
                round(float(s.mean()), 4) if s.notna().any() else None,
                len(vals),
                "yes" if is_binary else "no",
            )
        )
    rep.table(
        ["model", "dtype", "non_null", "min", "max",
            "mean", "n_distinct", "binary_0_1"],
        rows,
    )
    any_binary = [m for m, f in binary_flags.items() if f]
    mixed = len(any_binary) != len(binary_flags)
    rep.p(
        f"Binary-scored models: {len(any_binary)} of {len(binary_flags)}."
        + (" The set is MIXED, so a plain mean across the whole frame mixes "
           "coarse and fine-grained scales -- check this per eval_name before "
           "averaging." if mixed else "")
    )


def report_coverage(rep: Report, ctx: Context) -> None:
    df = ctx.df
    scores, resp, costs = ctx.score_cols(), ctx.response_cols(), ctx.cost_cols()
    if not scores:
        return
    n = len(df)
    rep.h2("6. Coverage: is the comparison fair and complete?")
    rep.p(
        "A routing evaluation is only valid on rows where every candidate "
        "model has a score. If model A is missing on the 5% of rows it would "
        "have failed, its average performance is inflated and any policy that "
        "picks A looks better than it is. This is the single most common way "
        "benchmark-derived routing results go wrong."
    )

    perf = ctx.perf_frame()
    cost = ctx.cost_frame()

    complete_scores = perf.notna().all(axis=1)
    # Only require a cost where a cost column actually exists: a model with no
    # cost column must not silently make every row "incomplete".
    cost_complete = (cost.notna().all(axis=1) if len(cost.columns)
                     else pd.Series(True, index=df.index))
    complete_all = complete_scores & cost_complete
    rep.table(
        ["property", "rows", "pct"],
        [
            ("total", n, 100.0),
            ("all models have a score", int(complete_scores.sum()),
             round(100.0 * complete_scores.mean(), 2)),
            ("all models have a score AND a cost", int(complete_all.sum()),
             round(100.0 * complete_all.mean(), 2)),
            ("at least one model missing a score", int((~complete_scores).sum()),
             round(100.0 * (~complete_scores).mean(), 2)),
        ],
    )
    rep.p(
        "Recommendation: do the routing study on the complete-score subset and "
        "report its size. If that subset is much smaller than the full frame, "
        "say so in the analysis rather than silently averaging over gaps."
    )

    rep.h3("Missingness per model")
    rep.p(
        "Also check whether missingness is random or systematic. If one model "
        "is missing on entire eval_name groups, its aggregate mean is computed "
        "on a different task mix than its competitors -- the comparison is "
        "confounded by the task distribution, not just by model quality."
    )
    rows = []
    for m in perf.columns:
        s = perf[m]
        rows.append(
            (
                m,
                int(s.notna().sum()),
                int(s.isna().sum()),
                round(100.0 * s.isna().mean(), 2),
                int(df[resp[m]].notna().sum()) if m in resp else None,
                int(cost[m].notna().sum()) if m in cost.columns else None,
            )
        )
    rep.table(["model", "score_present", "score_missing", "missing_pct",
               "response_present", "cost_present"], rows)

    if ctx.col_eval:
        rep.h3("Is missingness tied to the eval group?")
        miss_by_eval = perf.isna().groupby(df[ctx.col_eval]).mean()
        worst = miss_by_eval.max().sort_values(ascending=False).head(5)
        rep.table(["model", "max missing rate within any single eval_name"],
                  [(m, round(float(v), 3)) for m, v in worst.items()])


def report_oracle(rep: Report, ctx: Context) -> dict[str, Any]:
    df = ctx.df
    facts: dict[str, Any] = {}
    if not ctx.col_oracle:
        rep.p("No column with 'oracle' in its name was found; skipping.")
        return facts
    scores, costs = ctx.score_cols(), ctx.cost_cols()
    if not scores:
        return facts

    rep.h2("7. The oracle column, re-derived rather than trusted")
    rep.p(
        "`oracle_model_to_route_to` is the column most likely to be misread, "
        "and the one a supervised router would train on. So we do not describe "
        "it from memory: we rebuild it from the per-model scores and costs and "
        "see whether the stored values match. RouterBench's own convertor "
        "logic is documented as: if no model scores above 0, label "
        "`no_model_correct`; otherwise take the highest-scoring model, breaking "
        "ties by lowest total cost. That rule predicts a specific value for "
        "every row, which makes it falsifiable."
    )

    oracle = df[ctx.col_oracle]
    vc = oracle.value_counts(dropna=False)
    rep.h3("Stored value distribution")
    rep.table(["oracle value", "rows", "pct"],
              [(k, int(v), round(100.0 * v / len(df), 2)) for k, v in vc.items()])

    # ---- recompute -------------------------------------------------------
    perf = ctx.perf_frame()
    cost = ctx.cost_frame()
    common = [m for m in perf.columns if m in cost.columns]
    if not common:
        rep.p(
            "No model has both a score column and a cost column, so the documented "
            "tie-break rule cannot be reconstructed. Oracle meaning stays "
            "UNVERIFIED -- do not train on this column yet."
        )
        return facts
    perf, cost_c = perf[common], cost[common]

    best = perf.max(axis=1)
    tied = perf.eq(best, axis=0)

    # idxmin over a row whose tied-cost set is entirely NaN differs between
    # pandas versions (NaN in 2.x, ValueError in some paths), so only run it on
    # rows that actually have a score.
    has_any = best.notna()
    recomputed = pd.Series("<all_scores_missing>",
                           index=df.index, dtype=object)
    sub = cost_c.where(tied).loc[has_any]
    if len(sub):
        recomputed.loc[has_any] = sub.idxmin(axis=1).astype(object)
    no_scores = ~has_any
    recomputed = recomputed.mask(has_any & (best.fillna(0.0) <= 0.0),
                                 "no_model_correct")

    rep.h3("Recomputed vs stored")
    comparable = ~no_scores
    agree = (recomputed[comparable].astype(str)
             == oracle[comparable].astype(str))
    rep.table(
        ["property", "rows", "pct of comparable"],
        [
            ("comparable rows", int(comparable.sum()), 100.0),
            ("agree with documented rule", int(agree.sum()),
             round(100.0 * agree.mean(), 2) if len(agree) else None),
            ("disagree", int((~agree).sum()),
             round(100.0 * (~agree).mean(), 2) if len(agree) else None),
        ],
    )

    disagree_idx = agree[~agree].index[:10]
    if len(disagree_idx):
        rep.p(
            "First disagreements. If there are many, either the stored column "
            "uses a different rule than the documented one, or my tie-breaking "
            "assumption is wrong. Either way, do not use the stored column as "
            "a training target until you know which."
        )
        rows = []
        for idx in disagree_idx:
            sid = df.loc[idx, ctx.col_sample_id] if ctx.col_sample_id else idx
            row = []
            for m in list(common)[:3]:
                row.append(f"{m}:{perf.loc[idx, m]}/{cost_c.loc[idx, m]}")
            rows.append((sid, str(oracle.loc[idx]), str(recomputed.loc[idx]),
                         " ".join(row)))
        rep.table(["sample_id", "stored", "recomputed",
                  "sample model:score/cost"], rows)
    else:
        rep.p(
            "The stored column reproduces the documented rule exactly on every "
            "comparable row. That is strong evidence for what it means."
        )

    # ---- what the oracle implies economically ---------------------------
    rep.h3("What the oracle implies economically")
    rep.p(
        "This is the important part for a cost-saving project. The oracle is a "
        "QUALITY-FIRST label: it maximizes performance and only uses cost to "
        "break ties. It is not the cost-aware optimum. Its mean cost tells you "
        "what a perfect quality-chasing router would spend -- not the floor."
    )
    oracle_cost = pd.Series(np.nan, index=df.index)
    for m in common:
        mask = (oracle.astype(str) == m) & cost_c[m].notna()
        oracle_cost[mask] = cost_c.loc[mask, m]

    mean_cost = cost_c.mean()
    mean_perf = perf.mean()
    stats = []
    if len(mean_cost):
        exp = mean_cost.idxmax()
        cheapest = mean_cost.idxmin()
        bestm = mean_perf.idxmax()
        stats.append(("most expensive model (mean cost/query)", exp,
                      round(float(mean_cost[exp]), 6),
                      round(float(mean_perf[exp]), 4)))
        stats.append(("highest mean performance", bestm,
                      round(float(mean_cost[bestm]), 6),
                      round(float(mean_perf[bestm]), 4)))
        stats.append(("cheapest model", cheapest,
                      round(float(mean_cost[cheapest]), 6),
                      round(float(mean_perf[cheapest]), 4)))
    rep.table(["reference point", "model", "mean cost/query", "mean performance"],
              stats)

    occ = float(oracle_cost.mean())
    row = [("oracle policy (upper bound, uses ground-truth labels)", "varies",
            round(occ, 6),
            round(float(perf.max(axis=1).mean()), 4))]
    if len(mean_cost):
        row.append(("always the highest-performing model", bestm,
                    round(float(mean_cost[bestm]), 6),
                    round(float(mean_perf[bestm]), 4)))
        row.append(("always the cheapest model", cheapest,
                    round(float(mean_cost[cheapest]), 6),
                    round(float(mean_perf[cheapest]), 4)))
        base = float(mean_cost[bestm])
        if base > 0:
            rep.p(
                f"Oracle cost is {100.0 * occ / base:.1f}% of the "
                f"always-{bestm} baseline. That is the maximum saving available "
                "from perfect routing on this candidate set, with zero quality "
                "loss. Your 40-60% target should be judged against this number, "
                "not against 100% -- and note the oracle needed the answer key "
                "to get there, so a real router can only approach it."
            )
    rep.table(["policy", "model", "mean cost/query", "mean performance"], row)
    rep.p(
        "Caveat on that table: the oracle's 'performance' is the best score "
        "achievable on each row, so on binary-scored data it reads 1.0 whenever "
        "any model is right, while each always-X policy is averaged only over "
        "the rows where X has a score. For like-for-like numbers, re-run with "
        "--complete-case, which restricts every section to rows where all "
        "detected models are observed."
    )

    facts["oracle_agreement_pct"] = (
        round(100.0 * float(agree.mean()), 2) if len(agree) else None
    )
    facts["oracle_mean_cost"] = round(occ, 8)
    return facts


def report_tradeoff(rep: Report, ctx: Context) -> None:
    df = ctx.df
    perf, cost = ctx.perf_frame(), ctx.cost_frame()
    if perf.empty:
        return
    rep.h2("8. Per-model cost/quality frontier (the empirical basis for routing)")
    rep.p(
        "This table is the answer to 'which model should we use' before any "
        "router exists. Read it as a Pareto question: a model is dominated if "
        "another model is both cheaper and better on the same rows. Whatever "
        "survives is the set a router must choose between. This is also why "
        "predetermined Easy/Medium/Hard labels are unsafe -- the winner is a "
        "property of this table, per task, not of how hard a prompt looks."
    )
    oracle = df[ctx.col_oracle].astype(str) if ctx.col_oracle else None
    rows = []
    for m in perf.columns:
        c = cost[m] if m in cost.columns else pd.Series(np.nan, index=df.index)
        rows.append(
            (
                m,
                round(float(perf[m].mean()), 4),
                round(float(c.mean()), 6) if c.notna().any() else None,
                round(float(c.sum()), 4) if c.notna().any() else None,
                int((oracle == m).sum()) if oracle is not None else None,
                round(100.0 * (oracle == m).mean(),
                      2) if oracle is not None else None,
            )
        )
    rows.sort(key=lambda r: (r[2] is None, r[2]))
    rep.table(["model", "mean performance", "mean cost/query", "total cost",
               "oracle picks", "oracle share %"], rows)

    rep.p(
        "Cost per unit of performance helps compare models on different "
        "scales: cost_per_performance = mean_cost / mean_performance. Lower is "
        "better, but it is a crude ratio -- it says nothing about the "
        "distribution of quality, so use the per-eval table below for decisions."
    )


def report_evals(rep: Report, ctx: Context, top_n: int = 30) -> None:
    df = ctx.df
    if not ctx.col_eval:
        return
    perf, cost = ctx.perf_frame(), ctx.cost_frame()
    if perf.empty:
        return
    rep.h2("9. Does the best model change with the task type?")
    rep.p(
        "If one model won everywhere, routing would be trivial and the project "
        "would have nothing to find. This table shows the winner per source "
        "task. It is the empirical evidence for (or against) the whole premise, "
        "and it is the honest replacement for hand-assigned difficulty labels."
    )
    gp = df.groupby(df[ctx.col_eval])[list(
        perf.columns)].mean(numeric_only=True)
    gpc = (df.groupby(df[ctx.col_eval])[list(cost.columns)].mean(numeric_only=True)
           if len(cost.columns) else None)
    counts = df[ctx.col_eval].value_counts()

    has_cost = gpc is not None and len(getattr(gpc, "columns", [])) > 0
    rows = []
    for ev in counts.index[:top_n]:
        if ev not in gp.index:
            continue
        pr = gp.loc[ev]
        best_m = pr.idxmax()
        cheapest_m = (gpc.loc[ev].idxmin()
                      if has_cost and ev in gpc.index else None)
        best_cost = (float(gpc.loc[ev, best_m])
                     if has_cost and best_m in gpc.columns and ev in gpc.index
                     else None)
        rows.append(
            (
                ev,
                int(counts[ev]),
                best_m,
                round(float(pr[best_m]), 4),
                round(best_cost, 6) if best_cost is not None else None,
                cheapest_m,
                round(float(gpc.loc[ev, cheapest_m]), 6)
                if cheapest_m and ev in gpc.index else None,
            )
        )
    rep.table(["eval_name", "rows", "best model (mean perf)", "its perf",
               "its cost", "cheapest model", "its cost"], rows)

    winners = gp.idxmax(axis=1)
    rep.h3("Winner concentration")
    rep.table(["model", "number of eval_name groups it wins"],
              [(m, int(v)) for m, v in winners.value_counts().items()])
    rep.p(
        f"Distinct winning models: {winners.nunique()} across "
        f"{len(winners)} eval groups. If this is 1, the dataset does not "
        "support a routing story on task type alone. If it is several, the "
        "next question is whether those differences are larger than sampling "
        "noise -- a gap on 40 rows is not a finding."
    )


def report_costs(rep: Report, ctx: Context) -> None:
    df = ctx.df
    cost = ctx.cost_frame()
    if cost.empty:
        rep.p("No cost columns detected, so cost-based analysis is impossible.")
        return
    rep.h2("10. What cost measures, and what it does not")
    rep.p(
        "RouterBench's cost is a price reconstruction: prompt tokens plus "
        "completion tokens priced at the provider's list rate (Together AI for "
        "open models). It is a proxy for money, not a measurement of your own "
        "bill, and it contains no latency signal at all. Verify the "
        "length-driven structure below before quoting any saving."
    )
    rows = []
    responses = ctx.response_cols()
    for m in cost.columns:
        c = cost[m]
        row = [
            m,
            int(c.notna().sum()),
            round(float(c.mean()), 6),
            round(float(c.median()), 6),
            round(float(c.max()), 6),
            int((c <= 0).sum()),
            int((c < 0).sum()),
        ]
        if m in responses:
            length = df[responses[m]].astype(str).str.len()
            both = pd.DataFrame({"c": c, "l": length}).dropna()
            corr = both["c"].corr(both["l"]) if len(both) > 2 else np.nan
            row.append(round(float(corr), 3) if corr == corr else None)
        else:
            row.append(None)
        rows.append(row)
    rep.table(["model", "non_null", "mean", "median", "max", "count<=0",
               "count<0", "corr(cost, response_chars)"], rows)
    rep.p(
        "A correlation near +1 with response length confirms cost is driven by "
        "output length, which matters twice over: (a) the same model can look "
        "expensive or cheap depending on how verbose it is on a given task, and "
        "(b) any 'cost saving' from routing partly reflects shorter answers. "
        "Check quality and length together."
    )

    rep.h3("Response length (a token proxy, not a token count)")
    rep.p(
        "Character counts are not tokens. Use them for relative comparisons "
        "only; if you need real token counts, run the tokenizer yourself."
    )
    rows = []
    for m, c in ctx.response_cols().items():
        L = df[c].astype(str).str.len().where(df[c].notna())
        rows.append((m, int(L.notna().sum()), round(float(L.mean()), 1) if L.notna().any() else None,
                     round(float(L.median()), 1) if L.notna().any() else None,
                     int(L.max()) if L.notna().any() else None,
                     int((L == 0).sum())))
    rep.table(["model", "non_null", "mean chars", "median chars", "max chars",
               "empty strings"], rows)


def report_duplicates(rep: Report, ctx: Context) -> None:
    df = ctx.df
    rep.h2("11. Duplicates and identifier sanity")
    rep.p(
        "Duplicate prompts across splits are a leakage vector: a learned "
        "router can memorise a prompt it saw in training. Duplicate sample_ids "
        "break any row-level join."
    )
    rows = []
    if ctx.col_sample_id:
        vc = df[ctx.col_sample_id].value_counts()
        rows.append(("sample_id present", int(
            df[ctx.col_sample_id].notna().sum())))
        rows.append(("duplicate sample_id values", int((vc > 1).sum())))
        rows.append(
            ("rows involved in duplicate sample_id", int(vc[vc > 1].sum())))
    if ctx.col_prompt:
        p = df[ctx.col_prompt].astype(str)
        vc = p.value_counts()
        rows.append(("duplicate prompt strings", int((vc > 1).sum())))
        rows.append(
            ("rows involved in duplicate prompts", int(vc[vc > 1].sum())))
    rep.table(["check", "value"], rows)


def report_samples(rep: Report, ctx: Context, n: int = 3) -> list[dict[str, Any]]:
    df = ctx.df
    rep.h2("12. Representative records")
    rep.p(
        "Column meanings are settled by reading whole records, not by reading "
        "headers. These are chosen to be informative rather than random: one "
        "row where the oracle picks a cheap model, one where no model is "
        "correct, and one where the oracle picks the most expensive model -- "
        "the three cases a router has to handle differently."
    )
    # Positional picks, so this works whatever the index happens to be
    # (string index, duplicate index, RangeIndex).
    picks: list[int] = []
    if ctx.col_oracle:
        oracle = df[ctx.col_oracle].astype(str)
        cost = ctx.cost_frame()
        if len(cost.columns):
            mean_cost = cost.mean()
            for mask in (
                (oracle == mean_cost.idxmin()).to_numpy(),
                oracle.str.contains("no_model", case=False,
                                    na=False).to_numpy(),
                (oracle == mean_cost.idxmax()).to_numpy(),
            ):
                hits = np.flatnonzero(mask)
                if len(hits) and int(hits[0]) not in picks:
                    picks.append(int(hits[0]))
    for pos in range(len(df)):
        if len(picks) >= n:
            break
        if pos not in picks:
            picks.append(pos)

    records = []
    for pos in picks[:n]:
        row = df.iloc[pos]
        rep.h3(f"row (position {pos})")
        rows = []
        for col in df.columns:
            rows.append(
                (col, str(row[col].__class__.__name__), short(row[col], 200)))
        rep.table(["column", "type", "value"], rows)
        records.append({c: short(row[c], 400) for c in df.columns})
    return records


def report_flags(rep: Report, ctx: Context) -> None:
    df = ctx.df
    rep.h2("13. Automated red flags")
    rep.p("Checks with a fixed pass/fail criterion, so nothing is missed by eye.")
    checks = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append(("PASS" if ok else "WARN", name, detail))

    if ctx.col_oracle:
        vc = df[ctx.col_oracle].astype(str).value_counts()
        no_model = int(vc.get("no_model_correct", 0))
        checks.append(("NOTE", "rows where no model is correct",
                       f"{no_model} rows ({100.0 * no_model / len(df):.2f}%)"))
    scores = ctx.score_cols()
    for m, c in scores.items():
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(s):
            check(f"score in [0,1]: {m}", bool((s >= 0).all() and (s <= 1).all()),
                  f"min={s.min():.4g} max={s.max():.4g}")
    cost = ctx.cost_frame()
    for m in cost.columns:
        c = cost[m].dropna()
        if len(c):
            check(f"cost non-negative: {m}", bool((c >= 0).all()),
                  f"min={c.min():.4g} max={c.max():.4g}")
            check(f"cost is not a constant: {m}", safe_nunique(c) > 1,
                  f"n_distinct={safe_nunique(c)}")
    if ctx.col_prompt:
        p = df[ctx.col_prompt]
        check("prompt column is non-null strings", bool(p.notna().all()),
              f"{int(p.isna().sum())} NaN")
        multi = p.astype(str).str.strip().str.startswith("[").mean()
        if multi > 0.05:
            checks.append(("NOTE", "prompt looks like a list repr (multi-turn)",
                           f"{100 * multi:.1f}% of rows start with '['"))
    for kind in ("latency", "time", "token"):
        hits = [c for c in df.columns if kind in c.lower()]
        if hits:
            checks.append(
                ("NOTE", f"columns mentioning '{kind}'", ", ".join(hits[:5])))
    if not any("latency" in c.lower() or c.lower().endswith("_latency")
               for c in df.columns):
        checks.append(("NOTE", "no latency column",
                       "latency cannot be evaluated from this dataset; it must "
                       "be measured by serving the models yourself"))
    rep.table(["status", "check", "detail"], checks)


def report_limits(rep: Report) -> None:
    rep.h2("14. What this dataset cannot tell you")
    rep.p(
        "Stated explicitly so the limits travel with the numbers. Each item "
        "below is a question the benchmark does not answer, not a defect in "
        "your analysis -- but a reader will assume you over-claimed if you do "
        "not say so."
    )
    rep.bullets(
        [
            "Latency / time-to-first-token / throughput: absent (no column, so "
            "the cost-aware tri-objective router in the proposal cannot be "
            "evaluated on latency without your own serving measurements).",
            "Rates and prices are frozen at collection time; they are not "
            "today's provider prices.",
            "One response per model per prompt: no sampling variance, so you "
            "cannot distinguish a real quality gap from a lucky sample on any "
            "single row. Aggregate, and report counts.",
            "The oracle label was computed with the answer key available at "
            "routing time. A deployable policy has no such input, so the "
            "oracle is an upper bound, never a target you can reach.",
            "The oracle is quality-first with cost only as a tie-break; it does "
            "not encode any cost/quality tradeoff, so it cannot be used to "
            "justify a cost-saving target on its own.",
            "Prompt text is what was sent, so any router feature derived from "
            "it must be computed the same way at serving time.",
        ]
    )


# --------------------------------------------------------------------------
# Markdown assembly with manual-note preservation
# --------------------------------------------------------------------------
def load_manual_notes(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    if MANUAL_BEGIN in text and MANUAL_END in text:
        start = text.index(MANUAL_BEGIN) + len(MANUAL_BEGIN)
        end = text.index(MANUAL_END)
        return text[start:end].strip("\n")
    return ""


def write_markdown(out_path: Path, body: str, manual: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# RouterBench analysis\n\n"
        "This file has two parts. Everything above the manual-notes block is "
        "GENERATED by `src/inspect_routerbench.py` and is overwritten on every "
        "run -- do not edit it by hand, because it is your record of what the "
        "file measurably contains. Your interpretation goes inside the manual "
        "block, which the script preserves across runs.\n\n"
    )
    footer = (
        "\n" + MANUAL_BEGIN + "\n"
        + (manual if manual else
           "## Interpretation (write this yourself)\n\n"
           "- What does a 'performance' point mean for this dataset?\n"
           "- Which models are dominated, and which survive the frontier?\n"
           "- Is the per-eval winner stable or driven by small groups?\n"
           "- What will you do about rows where no model is correct?\n"
           "- Which parts of the proposed router architecture does this data\n"
           "  not support (e.g. latency), and where will that data come from?\n")
        + "\n" + MANUAL_END + "\n"
    )
    out_path.write_text(header + body + footer, encoding="utf-8")


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--path", default="data/raw/routerbench/routerbench_0shot.pkl")
    ap.add_argument("--out-md", default="docs/routerbench_analysis.md")
    ap.add_argument("--out-json", default="data/processed/schema_report.json")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--complete-case", action="store_true",
                    help="analyse only rows where every detected model has "
                         "a score (and a cost, if cost columns exist)")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

    path = Path(args.path)
    if not path.exists():
        print(f"ERROR: file not found: {path.resolve()}")
        print("Run this from the repository root, or pass --path explicitly.")
        return 2

    rep = Report()
    identity = report_identity(rep, path)

    try:
        df = pd.read_pickle(path)
    except Exception as exc:  # noqa: BLE001 - report, do not crash silently
        print(f"ERROR: pandas could not unpickle {path}: {exc!r}")
        return 3

    if not isinstance(df, pd.DataFrame):
        print(
            f"ERROR: pickled object is {type(df).__name__}, not a DataFrame.")
        print("Inspect it with `pickle.load` and report what it is before "
              "assuming a tabular layout.")
        return 4

    # --complete-case: restrict the whole report to rows where every detected
    # model is observed, so cost/quality means are like-for-like.
    if args.complete_case:
        probe = Context(df)
        perf, cost = probe.perf_frame(), probe.cost_frame()
        if perf.empty:
            print("WARNING: --complete-case needs model score columns; ignoring.")
        else:
            mask = perf.notna().all(axis=1)
            if len(cost.columns):
                mask &= cost.notna().all(axis=1)
            before = len(df)
            df = df.loc[mask].reset_index(drop=True)
            label = " and a cost" if len(cost.columns) else ""
            print(f"--complete-case: kept {len(df)} of {before} rows "
                  f"({100.0 * len(df) / before:.2f}%) where every detected "
                  f"model has a score{label}\n")

    shape = report_shape(rep, df)
    report_columns(rep, df)

    ctx = Context(df)
    report_roles(rep, ctx)
    report_scores(rep, ctx)
    report_coverage(rep, ctx)
    oracle_facts = report_oracle(rep, ctx)
    report_tradeoff(rep, ctx)
    report_evals(rep, ctx)
    report_costs(rep, ctx)
    report_duplicates(rep, ctx)
    records = report_samples(rep, ctx, args.samples)
    report_flags(rep, ctx)
    report_limits(rep)

    out_md = Path(args.out_md)
    write_markdown(out_md, rep.text(), load_manual_notes(out_md))

    facts = {
        "file": identity,
        "shape": shape,
        "n_models_detected": len(ctx.models),
        "models": ctx.models,
        "core_columns": {
            "prompt": ctx.col_prompt,
            "sample_id": ctx.col_sample_id,
            "eval_name": ctx.col_eval,
            "oracle": ctx.col_oracle,
        },
        "oracle": oracle_facts,
        "sample_records": records,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(
        facts, indent=2, default=str), encoding="utf-8")

    print(f"Wrote {out_md}")
    print(f"Wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
