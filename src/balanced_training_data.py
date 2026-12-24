"""Training-data selection for the balanced fine-tuning experiment.

* ``full``: the original training split (main experiments, the baseline).
* ``balanced``: every genre of every language is downsampled to the same
  moralization share (default 30%). The majority class of each genre is
  downsampled; the minority class is kept whole. Genres that would keep fewer than
  ``min_genre_moralizations`` moralizations are pooled with the next-smallest
  genres and balanced as one stratum instead of being dropped.
* ``size_control``: unbalanced, with the same number of training texts per
  language as ``balanced``. Texts are drawn proportionally from the genre x label
  strata, so each language keeps its original moralization share and genre mix.
  This separates the effect of balancing from the effect of having less data.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from model_data_paths import input_paths


TRAIN_CONDITIONS = ("full", "balanced", "size_control")
DEFAULT_TARGET_SHARE = 0.30
DEFAULT_MIN_GENRE_MORALIZATIONS = 30
LANGUAGE_ORDER = ("de", "en", "fr")


def condition_tag(condition, target_share=DEFAULT_TARGET_SHARE):
    """Suffix for output directories and model names; empty for the original runs."""
    if condition == "full":
        return ""
    return f"-{condition.replace('_', '')}{round(100 * target_share)}"


def load_train_records(language):
    with open(input_paths[language], "r", encoding="utf-8") as file:
        data = json.load(file)
    return [
        {
            "text_id": row["text_id"],
            "genre": row["genre"],
            "label": bool(row["contains_moralization"]),
        }
        for row in data
        if row["split"] == "train"
    ]


def _balanced_counts(negatives, moralizations, target_share):
    """Largest (negatives, moralizations) subset with the target share; downsamples the majority class."""
    if negatives + moralizations == 0:
        return 0, 0
    if moralizations / (negatives + moralizations) > target_share:
        return negatives, min(moralizations, round(target_share / (1 - target_share) * negatives))
    return min(negatives, round((1 - target_share) / target_share * moralizations)), moralizations


def _counts_by_stratum(records, key):
    counts = {}
    for row in records:
        stratum = counts.setdefault(key(row), [0, 0])
        stratum[row["label"]] += 1
    return counts


def pool_small_genres(genre_counts, target_share, min_moralizations):
    """Map each genre to its balancing stratum.

    Genres that would keep fewer than ``min_moralizations`` moralizations after
    balancing are pooled; if the pool is still too small, the genres with the next
    fewest balanced moralizations are added until it is large enough.
    """
    def balanced_moralizations(genres):
        negatives = sum(genre_counts[genre][0] for genre in genres)
        moralizations = sum(genre_counts[genre][1] for genre in genres)
        return _balanced_counts(negatives, moralizations, target_share)[1]

    order = sorted(genre_counts, key=lambda genre: (balanced_moralizations([genre]), genre))
    pool = [genre for genre in order if balanced_moralizations([genre]) < min_moralizations]
    remaining = [genre for genre in order if genre not in pool]
    while pool and remaining and balanced_moralizations(pool) < min_moralizations:
        pool.append(remaining.pop(0))

    pool_name = "pooled: " + " + ".join(sorted(pool))
    return {genre: (pool_name if genre in pool else genre) for genre in genre_counts}


def _allocate_proportionally(capacities, target_size):
    """Largest-remainder allocation of target_size over strata, proportional to their size."""
    total = sum(capacities.values())
    if target_size >= total:
        return dict(capacities)
    allocations = {key: math.floor(target_size * size / total) for key, size in capacities.items()}
    remainders = sorted(
        capacities,
        key=lambda key: (-(target_size * capacities[key] / total - allocations[key]), str(key)),
    )
    for key in remainders[: target_size - sum(allocations.values())]:
        allocations[key] += 1
    return allocations


def _sample_ids(records, size, rng):
    ids = sorted(row["text_id"] for row in records)
    if size >= len(ids):
        return set(ids)
    return {ids[int(index)] for index in rng.choice(len(ids), size=size, replace=False)}


def select_train_text_ids(
    language,
    condition,
    seed=42,
    target_share=DEFAULT_TARGET_SHARE,
    min_genre_moralizations=DEFAULT_MIN_GENRE_MORALIZATIONS,
):
    """Return (selected train text_ids, per-genre report rows) for one language."""
    if condition not in TRAIN_CONDITIONS:
        raise ValueError(f"Unknown training condition: {condition}")

    records = load_train_records(language)
    if condition == "full":
        selected = {row["text_id"] for row in records}
    else:
        language_seed = seed + 1000 * LANGUAGE_ORDER.index(language)
        genre_counts = _counts_by_stratum(records, key=lambda row: row["genre"])
        strata = pool_small_genres(genre_counts, target_share, min_genre_moralizations)

        balanced_selection = set()
        for stratum_index, stratum in enumerate(sorted(set(strata.values()))):
            stratum_records = [row for row in records if strata[row["genre"]] == stratum]
            negatives = [row for row in stratum_records if not row["label"]]
            moralizations = [row for row in stratum_records if row["label"]]
            n_negatives, n_moralizations = _balanced_counts(len(negatives), len(moralizations), target_share)
            rng = np.random.default_rng(language_seed + stratum_index)
            balanced_selection |= _sample_ids(negatives, n_negatives, rng)
            balanced_selection |= _sample_ids(moralizations, n_moralizations, rng)

        if condition == "balanced":
            selected = balanced_selection
        else:
            cells = _counts_by_stratum(records, key=lambda row: row["genre"])
            capacities = {
                (genre, label): cells[genre][label]
                for genre in sorted(cells)
                for label in (False, True)
                if cells[genre][label]
            }
            allocations = _allocate_proportionally(capacities, len(balanced_selection))
            rng = np.random.default_rng(language_seed + 500)
            selected = set()
            for (genre, label), size in allocations.items():
                cell_records = [row for row in records if row["genre"] == genre and row["label"] == label]
                selected |= _sample_ids(cell_records, size, rng)

    report = []
    genre_counts = _counts_by_stratum(records, key=lambda row: row["genre"])
    strata = (
        pool_small_genres(genre_counts, target_share, min_genre_moralizations)
        if condition == "balanced"
        else {genre: genre for genre in genre_counts}
    )
    selected_counts = _counts_by_stratum(
        [row for row in records if row["text_id"] in selected], key=lambda row: row["genre"]
    )
    for genre in sorted(genre_counts, key=lambda genre: -sum(genre_counts[genre])):
        negatives, moralizations = genre_counts[genre]
        kept_negatives, kept_moralizations = selected_counts.get(genre, [0, 0])
        report.append({
            "language": language,
            "condition": condition,
            "genre": genre,
            "stratum": strata[genre],
            "n_original": negatives + moralizations,
            "moralizations_original": moralizations,
            "share_original": moralizations / (negatives + moralizations),
            "n_selected": kept_negatives + kept_moralizations,
            "moralizations_selected": kept_moralizations,
            "share_selected": (
                kept_moralizations / (kept_negatives + kept_moralizations)
                if kept_negatives + kept_moralizations else float("nan")
            ),
        })
    return selected, report


def select_train_text_ids_for_languages(languages, condition, **kwargs):
    """Return ({language: selected text_ids}, report rows) for several languages."""
    selections, report = {}, []
    for language in LANGUAGE_ORDER:
        if language not in languages:
            continue
        selections[language], language_report = select_train_text_ids(language, condition, **kwargs)
        report.extend(language_report)
    return selections, report


def summarize_report(report):
    """Per-language totals of a report from select_train_text_ids."""
    totals = {}
    for row in report:
        total = totals.setdefault((row["language"], row["condition"]), [0, 0, 0, 0])
        total[0] += row["n_original"]
        total[1] += row["moralizations_original"]
        total[2] += row["n_selected"]
        total[3] += row["moralizations_selected"]
    return [
        {
            "language": language,
            "condition": condition,
            "n_original": n_original,
            "share_original": moralizations_original / n_original,
            "n_selected": n_selected,
            "moralizations_selected": moralizations_selected,
            "share_selected": moralizations_selected / n_selected,
            "moralizations_kept": moralizations_selected / moralizations_original,
        }
        for (language, condition), (n_original, moralizations_original, n_selected, moralizations_selected)
        in totals.items()
    ]


def write_report(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump({"by_genre": report, "by_language": summarize_report(report)}, file, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Data check for the balanced fine-tuning experiment.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target_share", type=float, default=DEFAULT_TARGET_SHARE)
    parser.add_argument("--min_genre_moralizations", type=int, default=DEFAULT_MIN_GENRE_MORALIZATIONS)
    parser.add_argument("--output_csv", type=str, default="../results/balanced_finetuning/train_composition.csv")
    args = parser.parse_args()

    import pandas as pd

    rows = []
    for condition in ("balanced", "size_control"):
        _, report = select_train_text_ids_for_languages(
            LANGUAGE_ORDER,
            condition,
            seed=args.seed,
            target_share=args.target_share,
            min_genre_moralizations=args.min_genre_moralizations,
        )
        rows.extend(report)
        print(f"\n=== {condition} ===")
        print(pd.DataFrame(summarize_report(report)).round(3).to_string(index=False))
        print(pd.DataFrame(report).drop(columns="condition").round(3).to_string(index=False))

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"\nSaved {output_path}")


if __name__ == "__main__":
    main()
