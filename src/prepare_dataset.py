"""Prepare the dataset for the experiments.

Combines the released English/French corpus with the German texts of the
Moralization Corpus and writes every file the scripts and notebooks read:

* ``multilingual_moralization_corpus.json``: the full corpus in the released
  format (used by the analysis notebooks).
* ``{language}_moralization_dataset.json`` for ``de``, ``en``, ``fr``,
  ``de->en`` and ``de->fr``: one file per language in the format used in the
  experiments (used by ``run_recognition.py``, ``run_sft_encoders.py`` and
  ``balanced_training_data.py``).
* ``moralization_dataset_instruct.json``: the instruction data for the causal
  LMs (used by ``run_sft_instruct.py`` via ``instruction_dataset.py``).

The released corpus contains every record (IDs, splits, genres, labels,
annotations), but for licensing reasons the German texts and their source
references are empty. They are filled in by ``text_id`` from the German JSON
files. German records whose text is not available (e.g. train/dev, which are
only available on request) are left out of all outputs.

Run from the ``src`` directory:

    python prepare_dataset.py
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import yaml

from model_data_paths import corpus_path, input_paths, instruct_dataset_path


REPO_DIR = Path(__file__).resolve().parent.parent
TRANSLATIONS = ("de->en", "de->fr")
NATIVE_LANGUAGES = ("de", "en", "fr")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--release",
        type=Path,
        default=REPO_DIR / "data/multilingual_moralization_corpus_en_fr.json",
        help="Released corpus (English/French texts, German records without texts).",
    )
    parser.add_argument(
        "--german",
        type=Path,
        nargs="+",
        default=None,
        help="German JSON files of the Moralization Corpus (test data; optionally train/dev). "
        "Default: every *.json file in data/de/moralization_corpus/.",
    )
    parser.add_argument(
        "--repeat_counts",
        type=Path,
        default=REPO_DIR / "data/instruct_repeat_counts.csv",
        help="Class-balancing repeat_count of every record for the instruction data.",
    )
    parser.add_argument(
        "--prompt",
        type=Path,
        default=REPO_DIR / "prompts/short_en_logit.yaml",
        help="Prompt used for the classification instructions.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Write all outputs to this directory instead of the paths in model_data_paths.py.",
    )
    return parser.parse_args()


def load_json_records(path):
    """A JSON list of records or a JSON Lines file."""
    with open(path, "r", encoding="utf-8") as file:
        content = file.read()
    try:
        records = json.loads(content)
    except json.JSONDecodeError:
        records = [json.loads(line) for line in content.splitlines() if line.strip()]
    if not isinstance(records, list):
        raise ValueError(f"{path}: expected a list of records.")
    return records


def write_json(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=4)
        file.write("\n")


def strip_prefix(text_id, language):
    prefix = f"{language}_"
    if not text_id.startswith(prefix):
        raise ValueError(f"Unexpected text_id {text_id!r} for language {language!r}.")
    return text_id[len(prefix):]


def experiment_text_id(record):
    """text_id as used in the experiments and in results/recognition/.

    The released IDs are prefixed with the language (``de_``, ``en_``, ``fr_``,
    ``de->en_``, ``de->fr_``). The native IDs drop the prefix, and some English
    IDs were renamed for the release (``en-Sach-Negativ-`` -> ``en-Sach-neg-``).
    Translations keep the prefix so they differ from their German source.
    """
    language = record["language"]
    if language in TRANSLATIONS:
        return record["text_id"]
    text_id = strip_prefix(record["text_id"], language)
    if language == "en":
        text_id = text_id.replace("en-Sach-neg-", "en-Sach-Negativ-")
    return text_id


def load_german_texts(paths):
    german = {}
    for path in paths:
        for record in load_json_records(path):
            if not record.get("text"):
                continue
            german[record["text_id"]] = record
        print(f"Loaded German texts from {path}")
    if not german:
        raise SystemExit(
            "No German texts found. Download the Moralization Corpus "
            "(http://corpora.ids-mannheim.de/repo/moralization-corpus/) and pass its JSON files with --german."
        )
    return german


def fill_german(release, german):
    corpus = []
    missing = Counter()
    mismatches = []
    for record in release:
        record = dict(record)
        language = record["language"]
        if language == "de":
            source = german.get(strip_prefix(record["text_id"], "de"))
            if source is None:
                missing[record["split"]] += 1
                continue
            for field in ("split", "contains_moralization"):
                if field in source and source[field] != record[field]:
                    mismatches.append((record["text_id"], field, source[field], record[field]))
            record["text"] = source["text"]
            record["meta_data"] = source.get("source", source.get("meta_data", ""))
        elif language in TRANSLATIONS:
            source = german.get(strip_prefix(record["text_id"], language))
            if source is not None:
                record["original_text_de"] = source["text"]
                record["meta_data"] = source.get("source", source.get("meta_data", ""))
        corpus.append(record)

    if mismatches:
        print(f"WARNING: {len(mismatches)} German records differ from the released corpus, e.g. {mismatches[:3]}")
    if missing:
        print(
            "WARNING: no German text for "
            + ", ".join(f"{count} {split}" for split, count in sorted(missing.items()))
            + " records; they are left out."
        )
    return corpus


def build_instruct_records(per_language, prompt_path, repeat_counts_path):
    with open(prompt_path, "r", encoding="utf-8") as file:
        prompt = yaml.safe_load(file)
    with open(repeat_counts_path, "r", encoding="utf-8") as file:
        repeat_counts = {row["text_id"]: int(row["repeat_count"]) for row in csv.DictReader(file)}

    records = []
    without_count = 0
    for language in NATIVE_LANGUAGES:
        for record, released_id in per_language[language]:
            if released_id not in repeat_counts:
                without_count += 1
            records.append({
                "id": f"{record['text_id']}_instruct_classification",
                "text_id": record["text_id"],
                "language": language,
                "split": record["split"],
                "text": record["text"],
                "contains_moralization": record["contains_moralization"],
                "system_prompt": prompt["system"],
                "user_prompt": prompt["user"].format(text=record["text"]),
                "gold_output": str(bool(record["contains_moralization"])),
                "repeat_count": repeat_counts.get(released_id, 1),
                "sentence_count": None,
            })
    if without_count:
        print(f"WARNING: {without_count} records have no repeat_count in {repeat_counts_path}; using 1.")
    return records


def main():
    args = parse_args()
    german_paths = args.german or sorted((REPO_DIR / "data/de/moralization_corpus").glob("*.json"))
    if args.output_dir:
        output_corpus = args.output_dir / Path(corpus_path).name
        output_paths = {language: args.output_dir / Path(input_paths[language]).name for language in input_paths if input_paths[language]}
        output_instruct = args.output_dir / Path(instruct_dataset_path).name
    else:
        output_corpus = Path(corpus_path)
        output_paths = {language: Path(path) for language, path in input_paths.items() if path}
        output_instruct = Path(instruct_dataset_path)

    release = load_json_records(args.release)
    corpus = fill_german(release, load_german_texts(german_paths))
    write_json(corpus, output_corpus)
    print(f"Wrote {len(corpus)} records to {output_corpus}")

    per_language = {language: [] for language in output_paths}
    for record in corpus:
        if record["language"] in per_language:
            per_language[record["language"]].append(({**record, "text_id": experiment_text_id(record)}, record["text_id"]))
    for language, records in per_language.items():
        write_json([record for record, _ in records], output_paths[language])
        splits = Counter(record["split"] for record, _ in records)
        print(f"Wrote {len(records)} {language} records ({', '.join(f'{s}: {n}' for s, n in sorted(splits.items()))}) to {output_paths[language]}")

    instruct = build_instruct_records(per_language, args.prompt, args.repeat_counts)
    write_json(instruct, output_instruct)
    print(f"Wrote {len(instruct)} instruction records to {output_instruct}")


if __name__ == "__main__":
    main()
