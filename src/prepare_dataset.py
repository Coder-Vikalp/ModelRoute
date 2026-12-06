
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

# Assumes this script is inside your project's scripts/ folder.
ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data/raw/routerbench/routerbench_0shot.pkl"
OUTPUT_DIR = ROOT / "data/processed"

PROMPT_COLUMN = None       # Set manually if automatic detection fails.
STRATIFY_COLUMN = "eval_name"

MAX_PROMPTS = 1000
RANDOM_SEED = 42

RESPONSE_SUFFIX = "|model_response"


# --------------------------------------------------
# 1. FIND THE PROMPT COLUMN
# --------------------------------------------------

def find_prompt_column(df):

    if PROMPT_COLUMN is not None:
        if PROMPT_COLUMN not in df.columns:
            raise ValueError(f"Prompt column not found: {PROMPT_COLUMN}")
        return PROMPT_COLUMN

    preferred = [
        "prompt", "query", "question",
        "instruction", "input", "user_query"
    ]

    lookup = {str(c).lower().strip(): c for c in df.columns}

    for name in preferred:
        if name in lookup:
            return lookup[name]

    for col in df.columns:
        name = str(col).lower()

        if any(term in name for term in
               ["prompt", "query", "question", "instruction"]):
            return col

    raise ValueError(
        "Could not identify prompt column. "
        f"Available columns: {list(df.columns)}. "
        "Set PROMPT_COLUMN manually."
    )


# --------------------------------------------------
# 2. COMPLEXITY CLASSIFICATION
# --------------------------------------------------

def classify_complexity(prompt):
    """
    Assign descriptive complexity metadata using simple text signals.

    These labels are heuristic estimates, NOT ground-truth labels.
    """

    text = str(prompt).lower()
    words = re.findall(r"\b\w+\b", text)
    word_count = len(words)

    score = 0
    reasons = []

    # Prompt length
    if word_count > 150:
        score += 2
        reasons.append("long prompt")

    elif word_count > 60:
        score += 1
        reasons.append("moderate prompt length")

    # Reasoning-related language
    reasoning_terms = [
        "step by step", "derive", "prove", "analyze",
        "reason", "evaluate", "compare", "justify",
        "multiple steps", "in detail", "solve"
    ]

    reasoning_count = sum(
        text.count(term) for term in reasoning_terms
    )

    if reasoning_count >= 2:
        score += 2
        reasons.append("multiple reasoning signals")

    elif reasoning_count == 1:
        score += 1
        reasons.append("reasoning requirement")

    # Technical language
    technical_terms = [
        "algorithm", "optimization", "equation",
        "mathematical", "proof", "architecture",
        "implementation", "debug", "recursion",
        "machine learning", "statistical",
        "differential equation"
    ]

    if any(term in text for term in technical_terms):
        score += 1
        reasons.append("technical content")

    # Multiple subtasks
    subtask_terms = [
        "first", "second", "third",
        "finally", "additionally"
    ]

    subtask_count = sum(
        len(re.findall(rf"\b{term}\b", text))
        for term in subtask_terms
    )

    if subtask_count >= 2:
        score += 1
        reasons.append("multiple subtasks")

    # Code-related content
    if "```" in text or "def " in text or "class " in text:
        score += 1
        reasons.append("code-related content")

    # Assign labels
    if score <= 1:
        label = "Easy"

    elif score <= 3:
        label = "Medium"

    else:
        label = "Hard"

    return pd.Series({
        "complexity_score": score,
        "complexity_label": label,
        "complexity_reason": (
            "; ".join(reasons)
            if reasons else "few complexity signals"
        ),
        "labeling_method": "heuristic_v1"
    })


# --------------------------------------------------
# 3. STRATIFIED SAMPLE ALLOCATION
# --------------------------------------------------

def allocate_rows(group_counts, sample_size):
    """
    Allocate an exact sample size proportionally across eval_name groups.

    First reserve one row for every group.
    Then distribute the remaining rows proportionally.
    Largest-remainder rounding ensures the final total is exact.
    """

    total = int(group_counts.sum())
    number_of_groups = len(group_counts)

    if sample_size >= total:
        return group_counts.astype(int)

    if sample_size <= 0:
        raise ValueError("Sample size must be positive.")

    if number_of_groups > sample_size:
        raise ValueError(
            f"There are {number_of_groups} eval_name groups, "
            f"but the requested sample has only {sample_size} rows. "
            "Increase the sample size to represent every group."
        )

    # Reserve one row per group.
    allocation = pd.Series(
        1, index=group_counts.index, dtype=int
    )

    # Remaining capacity in each group.
    capacity = group_counts.astype(int) - allocation

    remaining = sample_size - int(allocation.sum())

    if remaining == 0:
        return allocation

    # Proportional allocation of remaining rows.
    exact = capacity / capacity.sum() * remaining

    whole = np.floor(exact).astype(int)

    allocation += whole

    # Distribute leftover rows using largest fractional remainders.
    leftover = sample_size - int(allocation.sum())
    fractional = exact - whole

    for group in fractional.sort_values(ascending=False).index:

        if leftover == 0:
            break

        if allocation[group] < group_counts[group]:
            allocation[group] += 1
            leftover -= 1

    if int(allocation.sum()) != sample_size:
        raise RuntimeError(
            "Sample allocation did not reach the requested size.")

    return allocation


# --------------------------------------------------
# 4. STRATIFIED SAMPLING
# --------------------------------------------------

def stratified_sample(df, sample_size, seed):

    group_counts = df["_stratum"].value_counts().sort_index()

    allocation = allocate_rows(group_counts, sample_size)

    selected_groups = []

    for group_name, number_to_take in allocation.items():

        group = df[df["_stratum"] == group_name]

        selected = group.sample(
            n=int(number_to_take),
            random_state=seed
        )

        selected_groups.append(selected)

    sampled = pd.concat(selected_groups)

    # Preserve original dataset order.
    sampled = sampled.sort_values("_source_position")

    return sampled, group_counts


# --------------------------------------------------
# 5. ARGUMENTS
# --------------------------------------------------

def parse_args():

    parser = argparse.ArgumentParser(
        description="Prepare a RouterBench subset for ModelRoute."
    )

    parser.add_argument("--path", default=str(INPUT_FILE))
    parser.add_argument("--out-dir", default=str(OUTPUT_DIR))

    parser.add_argument(
        "--max-prompts",
        type=int,
        default=MAX_PROMPTS
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED
    )

    parser.add_argument(
        "--full",
        action="store_true",
        help="Export all usable rows without sampling."
    )

    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Keep repeated prompts within the same eval_name."
    )

    parser.add_argument(
        "--keep-responses",
        action="store_true",
        help="Keep large model-response text columns."
    )

    return parser.parse_args()


# --------------------------------------------------
# 6. MAIN PIPELINE
# --------------------------------------------------

def main():

    args = parse_args()

    input_file = Path(args.path)
    output_dir = Path(args.out_dir)

    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    if args.max_prompts <= 0:
        raise ValueError("--max-prompts must be positive.")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    print("Loading RouterBench...")

    df = pd.read_pickle(input_file)

    original_rows = len(df)

    print("Original shape:", df.shape)

    # Identify prompt column
    prompt_col = find_prompt_column(df)

    print("Prompt column:", prompt_col)

    # Require eval_name for actual stratification.
    if STRATIFY_COLUMN not in df.columns:
        raise ValueError(
            f"'{STRATIFY_COLUMN}' is missing. "
            "Cannot perform task-family stratified sampling."
        )

    work = df.copy()

    # Preserve original row identifiers.
    work["_source_row_id"] = work.index.map(str)

    # Reset index to ensure unique internal row positions.
    work = work.reset_index(drop=True)

    work["_source_position"] = np.arange(len(work))

    # Clean prompt text.
    work[prompt_col] = (
        work[prompt_col]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    blank_dropped = int((work[prompt_col] == "").sum())

    work = work[work[prompt_col] != ""].copy()

    # Use RouterBench's eval_name as the sampling group.
    work["_stratum"] = (
        work[STRATIFY_COLUMN]
        .astype("string")
        .fillna("<missing>")
        .astype(str)
    )

    # Count repeated prompts across all task families.
    repeated_prompt_rows = int(
        work[prompt_col].duplicated(keep=False).sum()
    )

    # Remove duplicates only within the same eval_name.
    # Identical prompts from different task families are retained.
    duplicate_dropped = 0

    if not args.keep_duplicates:

        duplicate_mask = work.duplicated(
            subset=["_stratum", prompt_col],
            keep="first"
        )

        duplicate_dropped = int(duplicate_mask.sum())

        work = work[~duplicate_mask].copy()

    print("Blank prompts dropped:", blank_dropped)
    print("Duplicates dropped within eval_name:", duplicate_dropped)
    print("Rows available after cleaning:", len(work))

    if len(work) == 0:
        raise ValueError("No usable prompts remain.")

    # Sampling
    if args.full or args.max_prompts >= len(work):

        sampled = work.copy()

        before_counts = (
            work["_stratum"].value_counts().sort_index()
        )

        print("Sampling skipped; exporting all usable rows.")

    else:

        sampled, before_counts = stratified_sample(
            work,
            args.max_prompts,
            args.seed
        )

        print(
            f"Selected {len(sampled)} rows using stratified "
            f"sampling over {STRATIFY_COLUMN}."
        )

    # Coverage report BEFORE removing internal columns.
    after_counts = sampled["_stratum"].value_counts()

    coverage = {}

    for group in before_counts.index:

        coverage[str(group)] = {
            "available": int(before_counts[group]),
            "exported": int(after_counts.get(group, 0))
        }

    # Add source row ID.
    sampled["source_row_id"] = sampled["_source_row_id"]

    # Add a consistent prompt field.
    sampled["task_prompt"] = sampled[prompt_col]

    # Flag duplicates that remain in the selected data.
    sampled["duplicate_prompt"] = (
        sampled[prompt_col].duplicated(keep=False)
    )

    # Complexity classification.
    print("Assigning complexity metadata...")

    complexity = sampled[prompt_col].apply(classify_complexity)

    for column in complexity.columns:
        sampled[column] = complexity[column]

    # Remove internal helper columns.
    sampled = sampled.drop(
        columns=[
            "_source_row_id",
            "_source_position",
            "_stratum"
        ]
    )

    # Drop large response-text columns.
    # Benchmark score and cost columns are retained.
    dropped_response_columns = []

    if not args.keep_responses:

        dropped_response_columns = [
            col for col in sampled.columns
            if str(col).endswith(RESPONSE_SUFFIX)
        ]

        sampled = sampled.drop(columns=dropped_response_columns)

    # Export
    csv_path = output_dir / "modelroute_benchmark.csv"

    jsonl_path = output_dir / "modelroute_benchmark.jsonl"

    summary_path = output_dir / "dataset_summary.json"

    sampled.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    sampled.to_json(
        jsonl_path,
        orient="records",
        lines=True,
        force_ascii=False
    )

    # Summary statistics
    complexity_counts = (
        sampled["complexity_label"].value_counts()
    )

    report = {

        "source_file": input_file.name,

        "original_rows": int(original_rows),

        "rows_after_cleaning": int(len(work)),

        "blank_prompt_rows_dropped": blank_dropped,

        "duplicate_rows_dropped_within_eval_name": duplicate_dropped,

        "rows_involved_in_repeated_prompts_across_eval_names":
            repeated_prompt_rows,

        "exported_rows": int(len(sampled)),

        "requested_max_rows": int(args.max_prompts),

        "sampling_method": (
            "proportional_stratified_sampling"
            if len(sampled) < len(work)
            else "no_sampling"
        ),

        "stratification_column": STRATIFY_COLUMN,

        "random_seed": int(args.seed),

        "prompt_column": str(prompt_col),

        "complexity_label_method": "heuristic_v1_descriptive_only",

        "complexity_distribution": {
            str(label): int(count)
            for label, count in complexity_counts.items()
        },

        "eval_name_coverage": coverage,

        "dropped_response_columns": [
            str(c) for c in dropped_response_columns
        ],

        "output_files": {

            "csv": {
                "path": str(csv_path),
                "bytes": int(csv_path.stat().st_size)
            },

            "jsonl": {
                "path": str(jsonl_path),
                "bytes": int(jsonl_path.stat().st_size)
            }
        }
    }

    with open(summary_path, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Console report
    print("\nEVAL_NAME COVERAGE (available -> exported)")

    for group, values in coverage.items():

        print(
            f"  {group}: "
            f"{values['available']} -> {values['exported']}"
        )

    print("\nCOMPLEXITY DISTRIBUTION (heuristic only)")

    print(complexity_counts.to_string())

    print("\nDATASET PREPARATION COMPLETE")

    print("Rows:", len(sampled))
    print("Columns:", len(sampled.columns))

    print("\nFiles generated:")

    print(csv_path)
    print(jsonl_path)
    print(summary_path)

    print(
        "\nNote: dropping response columns reduces export size, "
        "not the time required to load the original pickle."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
