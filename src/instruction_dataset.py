import random
import json
from pathlib import Path
from typing import Optional

import numpy as np
import yaml
from datasets import Dataset, DatasetDict, load_dataset

from language_selection import selected_languages
from model_data_paths import instruct_dataset_path


VILLANOVA_DATASET_PATH = "VillanovaAI/villanova-sft-2603"
LIMA_X_DATASET_PATH = "lamarr-org/Lima-X"
MORCORP_DATASET_PATH = Path(instruct_dataset_path)
SUPER_GLUE_DATASET_PATH = "aps/super_glue"
SUPER_GLUE_BINARY_TASKS = ("boolq", "rte", "wic")
XNLI_DATASET_PATH = "facebook/xnli"
XNLI_LANGUAGES = ("de", "fr", "en")
PROMPTS_PATH = Path(__file__).resolve().parent / "../prompts"
MORCORP_DEV_TEST_MORALIZATION_RATIO = 0.33
LANGUAGE_ALIASES = {
    "deu": "de",
    "eng": "en",
    "fra": "fr",
    # "ita": "it"
}


def _normalize_language(language: Optional[str]) -> str:
    code = (language or "").strip().lower()
    return LANGUAGE_ALIASES.get(code, code)

def _language_is_selected(language: str, input_language: Optional[str]) -> bool:
    return _normalize_language(language) in selected_languages(input_language)


def _sample_rows(
    rows,
    limit: Optional[int],
    seed: int,
    replace: bool = False,
):
    if limit is None:
        return rows
    if not rows:
        if limit == 0:
            return []
        raise ValueError("Cannot sample from an empty dataset.")
    if not replace and limit >= len(rows):
        return rows

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(rows), size=limit, replace=replace)
    return [rows[int(index)] for index in indices]


def _sample_balanced_binary_rows(rows, limit: Optional[int], seed: int):
    rows_by_label = {
        False: [row for row in rows if not row["label"]],
        True: [row for row in rows if row["label"]],
    }
    per_label_limit = min(
        len(rows_by_label[False]),
        len(rows_by_label[True]),
    )
    if limit is not None:
        per_label_limit = min(per_label_limit, limit // 2)

    selected = []
    for label_index, label in enumerate((False, True)):
        selected.extend(
            _sample_rows(
                rows_by_label[label],
                per_label_limit,
                seed + label_index,
            )
        )
    random.Random(seed).shuffle(selected)
    return selected


def _sample_rows_stratified(rows, limit: Optional[int], seed: int, key: str):
    if limit is None or limit >= len(rows):
        return rows

    rows_by_stratum = {}
    for row in rows:
        rows_by_stratum.setdefault(row[key], []).append(row)

    target_size = min(limit, len(rows))
    total_rows = len(rows)
    allocations = {}
    fractional_parts = []
    for stratum, stratum_rows in rows_by_stratum.items():
        exact_size = target_size * len(stratum_rows) / total_rows
        allocation = min(len(stratum_rows), int(exact_size))
        allocations[stratum] = allocation
        fractional_parts.append((exact_size - allocation, stratum))

    remaining = target_size - sum(allocations.values())
    for _, stratum in sorted(fractional_parts, key=lambda item: (-item[0], item[1])):
        if remaining == 0:
            break
        if allocations[stratum] < len(rows_by_stratum[stratum]):
            allocations[stratum] += 1
            remaining -= 1

    selected = []
    for stratum_index, (stratum, stratum_rows) in enumerate(rows_by_stratum.items()):
        selected.extend(
            _sample_rows(
                stratum_rows,
                allocations[stratum],
                seed + stratum_index,
            )
        )

    random.Random(seed).shuffle(selected)
    return selected


def _sample_classification_rows(rows, limit: int, seed: int):
    moralization_rows = [
        row for row in rows if row.get("contains_moralization") is True
    ]
    non_moralization_rows = [
        row for row in rows if row.get("contains_moralization") is False
    ]
    moralization_count = min(
        len(moralization_rows),
        int(round(limit * MORCORP_DEV_TEST_MORALIZATION_RATIO)),
    )
    non_moralization_count = min(
        len(non_moralization_rows),
        limit - moralization_count,
    )
    remaining = limit - moralization_count - non_moralization_count
    if remaining:
        additional_moralizations = min(
            remaining,
            len(moralization_rows) - moralization_count,
        )
        moralization_count += additional_moralizations
        remaining -= additional_moralizations
    if remaining:
        raise ValueError(
            "MorCorp classification rows do not contain enough labeled examples "
            f"to sample {limit} rows."
        )

    selected = _sample_rows(
        moralization_rows,
        moralization_count,
        seed,
    )
    selected.extend(
        _sample_rows(
            non_moralization_rows,
            non_moralization_count,
            seed + 1,
        )
    )
    random.Random(seed).shuffle(selected)
    return selected


def _sample_morcorp_dev_test_rows(
    rows,
    limit: Optional[int],
    seed: int,
    instruction_types=None,
):
    instruction_types = set(instruction_types or ("generation", "classification"))
    rows_by_language = {}
    for row in rows:
        if row["id"].endswith("_instruct_reproduction"):
            task = "generation"
        elif row["id"].endswith("_instruct_classification"):
            task = "classification"
        else:
            continue
        rows_by_language.setdefault(row["language"], {}).setdefault(
            task, []
        ).append(row)

    if instruction_types == {"generation", "classification"}:
        pair_counts = {
            language: min(
                len(task_rows.get("generation", [])),
                len(task_rows.get("classification", [])),
            )
            for language, task_rows in rows_by_language.items()
        }
        total_pairs = sum(pair_counts.values())
        if limit is None or 2 * total_pairs <= limit:
            target_counts = pair_counts
        else:
            target_counts = _allocate_stratified_counts(pair_counts, limit // 2)
    else:
        row_counts = {
            language: sum(
                len(task_rows.get(task_name, []))
                for task_name in instruction_types
            )
            for language, task_rows in rows_by_language.items()
        }
        if limit is None or sum(row_counts.values()) <= limit:
            target_counts = row_counts
        else:
            target_counts = _allocate_stratified_counts(row_counts, limit)

    selected = []
    for language_index, (language, task_rows) in enumerate(rows_by_language.items()):
        target_count = target_counts[language]
        if instruction_types == {"generation", "classification"}:
            selected.extend(
                _sample_rows(
                    task_rows["generation"],
                    target_count,
                    seed + language_index * 100,
                )
            )
            selected.extend(
                _sample_classification_rows(
                    task_rows["classification"],
                    target_count,
                    seed + language_index * 100 + 1,
                )
            )
            continue

        task_rows = [
            row
            for task_name in instruction_types
            for row in task_rows.get(task_name, [])
        ]
        selected.extend(
            _sample_rows(
                task_rows,
                target_count,
                seed + language_index * 100,
            )
        )

    random.Random(seed).shuffle(selected)
    return selected


def _allocate_stratified_counts(capacities, target_size):
    total_capacity = sum(capacities.values())
    if target_size >= total_capacity:
        return capacities.copy()

    allocations = {}
    fractional_parts = []
    for stratum, capacity in capacities.items():
        exact_size = target_size * capacity / total_capacity
        allocation = min(capacity, int(exact_size))
        allocations[stratum] = allocation
        fractional_parts.append((exact_size - allocation, stratum))

    remaining = target_size - sum(allocations.values())
    for _, stratum in sorted(fractional_parts, key=lambda item: (-item[0], item[1])):
        if remaining == 0:
            break
        if allocations[stratum] < capacities[stratum]:
            allocations[stratum] += 1
            remaining -= 1

    return allocations


def _expand_records(records):
    expanded_records = []
    for row in records:
        repeat_count = int(row.get("repeat_count", 1))
        if repeat_count < 1:
            raise ValueError(
                f"Dataset repeat_count must be positive, got {repeat_count} for {row['id']}."
            )
        expanded_records.extend([row] * repeat_count)
    return expanded_records


def _deduplicate_records_by_id(records):
    unique_records = []
    seen_ids = set()
    for row in records:
        if row["id"] in seen_ids:
            continue
        seen_ids.add(row["id"])
        unique_records.append(row)
    return unique_records


def _sample_morcorp_splits(
    records,
    n_per_language,
    max_test_dev_size,
    seed,
    instruction_types=None,
    input_language=None,
    train_text_ids=None,
    ignore_repeat_count=False,
):
    """train_text_ids: optional {language: set of text_ids} restricting the train split
    (balanced fine-tuning experiment). ignore_repeat_count: sample train rows uniformly
    instead of expanding them by their class-balancing repeat_count."""
    instruction_types = set(instruction_types or ("generation", "classification"))
    records_by_language_and_split = {}
    for row in records:
        language = _normalize_language(row.get("language"))
        if not _language_is_selected(language, input_language):
            continue
        if row["id"].endswith("_instruct_reproduction"):
            instruction_type = "reproduction"
        elif row["id"].endswith("_instruct_classification"):
            instruction_type = "classification"
        else:
            continue
        if instruction_type == "reproduction" and "generation" not in instruction_types:
            continue
        if instruction_type == "classification" and "classification" not in instruction_types:
            continue

        split = "test" if row["split"] in ("test", "test-150") else row["split"]
        if (
            split == "train"
            and train_text_ids is not None
            and row["text_id"] not in train_text_ids.get(language, ())
        ):
            continue
        records_by_language_and_split.setdefault(
            (language, split, instruction_type), []
        ).append(row)

    selected_splits = {split: [] for split in ("train", "dev", "test")}
    languages = (
        language
        for language in ("de", "en", "fr")
        if _language_is_selected(language, input_language)
    )
    for language_index, language in enumerate(languages):
        for split_index, split in enumerate(("train", "dev", "test")):
            split_records = []
            for instruction_type in ("reproduction", "classification"):
                task_name = "generation" if instruction_type == "reproduction" else instruction_type
                if task_name not in instruction_types:
                    continue
                records_for_type = records_by_language_and_split.get(
                    (language, split, instruction_type), []
                )
                if split == "train" and not ignore_repeat_count:
                    records_for_type = _expand_records(records_for_type)
                else:
                    records_for_type = _deduplicate_records_by_id(records_for_type)
                split_records.extend(
                    {
                        "id": row["id"],
                        "language": row["language"],
                        "contains_moralization": row.get("contains_moralization"),
                        "messages": [
                            {"role": "system", "content": row["system_prompt"]},
                            {"role": "user", "content": row["user_prompt"]},
                            {"role": "assistant", "content": row["gold_output"]},
                        ],
                    }
                    for row in records_for_type
                )
            selected_splits[split].extend(
                _sample_rows(
                    split_records,
                    n_per_language,
                    seed + split_index * 1000 + language_index,
                    replace=split == "train" and n_per_language is not None,
                )
            )

    for split, split_seed in (("dev", 4201), ("test", 4203)):
        selected_splits[split] = _sample_morcorp_dev_test_rows(
            selected_splits[split],
            max_test_dev_size,
            split_seed,
            instruction_types=instruction_types,
        )

    return DatasetDict({
        split: Dataset.from_list([
            row
            for row in rows
        ])
        for split, rows in selected_splits.items()
    })


def _extract_single_turn(messages):
    if not isinstance(messages, list):
        return None

    extracted = []
    seen_user = False
    seen_assistant = False

    for message in messages:
        if not isinstance(message, dict):
            continue

        role = str(message.get("role") or "").strip().lower()
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            continue

        if role == "system" and not seen_user:
            extracted.append({"role": "system", "content": content.strip()})
        elif role == "user" and not seen_user:
            extracted.append({"role": "user", "content": content.strip()})
            seen_user = True
        elif role == "assistant" and seen_user and not seen_assistant:
            extracted.append({"role": "assistant", "content": content.strip()})
            seen_assistant = True
            break

    if (
        len(extracted) >= 2
        and extracted[-2]["role"] == "user"
        and extracted[-1]["role"] == "assistant"
    ):
        return extracted
    return None


def _is_valid_sft_row(messages):
    return _extract_single_turn(messages) is not None


def _split_rows(rows, seed: int):
    if not rows:
        return {"train": [], "dev": [], "test": []}

    shuffled = rows[:]
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    total = len(shuffled)

    if total == 1:
        return {"train": shuffled, "dev": [], "test": []}
    if total == 2:
        return {"train": [shuffled[0]], "dev": [], "test": [shuffled[1]]}

    train_size = max(1, int(round(total * 0.8)))
    dev_size = max(1, int(round(total * 0.1)))
    test_size = total - train_size - dev_size
    if test_size < 0:
        test_size = 0

    splits = {"train": [], "dev": [], "test": []}
    cursor = 0
    for split_name, size in [("train", train_size), ("dev", dev_size), ("test", test_size)]:
        if size > 0:
            splits[split_name] = shuffled[cursor:cursor + size]
            cursor += size

    return splits


def _split_balanced_binary_rows(rows, seed: int):
    split_rows = {"train": [], "dev": [], "test": []}
    task_names = sorted({row["task"] for row in rows})
    for task_index, task_name in enumerate(task_names):
        task_rows = [row for row in rows if row["task"] == task_name]
        for label_index, label in enumerate((False, True)):
            label_text = "True" if label else "False"
            label_rows = [
                row
                for row in task_rows
                if row["messages"][-1]["content"] == label_text
            ]
            label_splits = _split_rows(
                label_rows,
                seed + task_index * 10 + label_index,
            )
            for split_name in split_rows:
                split_rows[split_name].extend(label_splits[split_name])

    for split_index, split_name in enumerate(split_rows):
        random.Random(seed + split_index + 2).shuffle(split_rows[split_name])
    return split_rows


def build_villanova_instruction_dataset(
    dataset=None,
    dataset_name: str = VILLANOVA_DATASET_PATH,
    n_per_language: Optional[int] = None,
    max_test_dev_size: Optional[int] = 500,
    seed: int = 42,
    input_language: Optional[str] = None,
):
    if dataset is None:
        dataset = load_dataset(dataset_name, split="train")

    rows_by_language = {"de": [], "en": [], "fr": []}
    for row in dataset:
        language = _normalize_language(row.get("language"))
        if language not in rows_by_language or not _language_is_selected(language, input_language):
            continue

        messages = _extract_single_turn(row.get("messages"))
        if not _is_valid_sft_row(messages):
            continue

        rows_by_language[language].append({
            "language": language,
            "messages": messages,
            "source_data": row.get("source_data"),
            "subset": row.get("subset"),
            "category": row.get("category"),
        })

    all_splits = {"train": [], "dev": [], "test": []}
    for language in ["de", "en", "fr"]:
        sampled_rows = _sample_rows(
            rows_by_language.get(language, []),
            n_per_language,
            seed + sum(ord(ch) for ch in language),
        )
        split_rows = _split_rows(sampled_rows, seed + sum(ord(ch) for ch in language) + 7)
        for split_name, items in split_rows.items():
            for item in items:
                all_splits[split_name].append({
                    "language": item["language"],
                    "messages": item["messages"],
                    "source_data": item.get("source_data"),
                    "subset": item.get("subset"),
                    "category": item.get("category"),
                })

    for split_name, split_seed in [("test", seed + 101), ("dev", seed + 103)]:
        selected_rows = _sample_rows_stratified(
            all_splits[split_name],
            max_test_dev_size,
            split_seed,
            key="language",
        )
        selected_ids = {id(row) for row in selected_rows}
        unused_rows = [row for row in all_splits[split_name] if id(row) not in selected_ids]
        all_splits[split_name] = selected_rows
        all_splits["train"].extend(unused_rows)

    random.Random(seed + 107).shuffle(all_splits["train"])

    return DatasetDict({
        split_name: Dataset.from_list(rows)
        for split_name, rows in all_splits.items()
    })


def _normalize_lima_x_messages(row, language_name=None):
    messages = []
    for turn in row.get("conversations") or []:
        role = {"human": "user", "gpt": "assistant"}.get(turn.get("from"))
        content = turn.get("value")
        if role is None or not isinstance(content, str) or not content.strip():
            continue
        messages.append({"role": role, "content": content.strip()})

    if len(messages) < 2 or messages[-2]["role"] != "user" or messages[-1]["role"] != "assistant":
        return None
    if language_name is not None:
        messages[-2]["content"] += f"\n\nAnswer in {language_name}!"
    return messages


def build_lima_x_instruction_dataset(
    dataset_configs=("DE", "EN", "FR"),
    n_per_language: Optional[int] = None,
    max_test_dev_size: Optional[int] = 500,
    seed: int = 42,
    input_language: Optional[str] = None,
):
    language_names = {"DE": "German", "EN": "English", "FR": "French"}
    all_splits = {"train": [], "dev": [], "test": []}

    for language_index, config in enumerate(dataset_configs):
        if not _language_is_selected(config.lower(), input_language):
            continue
        for source_split, output_split in (("train", "train"), ("val", "dev")):
            rows = []
            for row in load_dataset(LIMA_X_DATASET_PATH, config, split=source_split):
                messages = _normalize_lima_x_messages(row)
                if messages is None:
                    continue
                rows.append({
                    "id": row.get("id"),
                    "language": config.lower(),
                    "messages": messages,
                })

            limit = n_per_language if output_split == "train" else max_test_dev_size
            rows = _sample_rows(rows, limit, seed + language_index)
            all_splits[output_split].extend(rows)

    random.Random(seed + 107).shuffle(all_splits["train"])
    return DatasetDict({
        split_name: Dataset.from_list(rows)
        for split_name, rows in all_splits.items()
    })


def build_lima_x_en_prompt_instruction_dataset(
    n_per_language: Optional[int] = None,
    max_test_dev_size: Optional[int] = 500,
    seed: int = 42,
    input_language: Optional[str] = None,
):
    language_names = {"EN": "English", "DE": "German", "FR": "French"}

    def get_message_pair(row):
        messages = []
        for turn in row.get("conversations") or []:
            role = {"human": "user", "gpt": "assistant"}.get(turn.get("from"))
            content = turn.get("value")
            if role is not None and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content.strip()})
        if len(messages) < 2 or messages[-2]["role"] != "user" or messages[-1]["role"] != "assistant":
            return None
        return messages[-2]["content"], messages[-1]["content"]

    all_splits = {"train": [], "dev": [], "test": []}
    for language_index, language in enumerate(language_names):
        if not _language_is_selected(language.lower(), input_language):
            continue
        for source_split, output_split in (("train", "train"), ("val", "dev")):
            english_rows = {}
            for row in load_dataset(LIMA_X_DATASET_PATH, "EN", split=source_split):
                pair = get_message_pair(row)
                row_id = row.get("id")
                if pair is None or not isinstance(row_id, str):
                    continue
                english_rows[row_id.rsplit("_", 1)[0]] = pair[0]

            rows = []
            for row in load_dataset(LIMA_X_DATASET_PATH, language, split=source_split):
                pair = get_message_pair(row)
                row_id = row.get("id")
                translation_key = row_id.rsplit("_", 1)[0] if isinstance(row_id, str) else None
                english_question = english_rows.get(translation_key)
                if pair is None or english_question is None:
                    continue

                rows.append({
                    "id": f"{translation_key}_EN_to_{language}",
                    "language": language.lower(),
                    "messages": [
                        {
                            "role": "user",
                            "content": f"{english_question}\n\nAnswer in {language_names[language]}!",
                        },
                        {"role": "assistant", "content": pair[1]},
                    ],
                })

            limit = n_per_language if output_split == "train" else max_test_dev_size
            all_splits[output_split].extend(
                _sample_rows(rows, limit, seed + language_index)
            )

    random.Random(seed + 107).shuffle(all_splits["train"])
    return DatasetDict({
        split_name: Dataset.from_list(rows)
        for split_name, rows in all_splits.items()
    })


def build_morcorp_instruction_dataset(
    dataset=None,
    dataset_path=MORCORP_DATASET_PATH,
    n_per_language: Optional[int] = None,
    max_test_dev_size: Optional[int] = 500,
    seed: int = 42,
    instruction_types=None,
    input_language: Optional[str] = None,
    train_text_ids=None,
    ignore_repeat_count: bool = False,
):
    if dataset is None:
        with open(dataset_path, "r", encoding="utf-8") as file:
            dataset = json.load(file)

    return _sample_morcorp_splits(
        dataset,
        n_per_language=n_per_language,
        max_test_dev_size=max_test_dev_size,
        seed=seed,
        instruction_types=instruction_types,
        input_language=input_language,
        train_text_ids=train_text_ids,
        ignore_repeat_count=ignore_repeat_count,
    )


def _load_super_glue_prompt(task):
    prompt_path = PROMPTS_PATH / f"super_glue_{task}.yaml"
    with open(prompt_path, "r", encoding="utf-8") as file:
        prompt = yaml.safe_load(file)

    if not isinstance(prompt, dict) or not isinstance(prompt.get("user"), str):
        raise ValueError(f"SuperGLUE prompt must define a user template: {prompt_path}")
    return prompt


def _make_super_glue_binary_example(task, row, prompt):
    instruction = prompt["user"].format(**row)
    messages = [{"role": "user", "content": instruction}]
    if isinstance(prompt.get("system"), str) and prompt["system"].strip():
        messages.insert(0, {"role": "system", "content": prompt["system"]})
    return {
        "id": f"super_glue_{task}_{row.get('idx', row.get('id', 'unknown'))}",
        "task": f"super_glue_{task}",
        "language": "en",
        "messages": messages + [
            {"role": "assistant", "content": "True" if row["label"] else "False"},
        ],
    }


def _make_xnli_binary_example(language, row, prompt):
    binary_row = {
        "premise": row["premise"],
        "hypothesis": row["hypothesis"],
        "label": row["label"] == 0,
        "idx": row.get("idx", "unknown"),
    }
    example = _make_super_glue_binary_example("xnli", binary_row, prompt)
    example["task"] = f"xnli_{language}"
    example["language"] = language
    return example


def build_xnli_instruction_dataset(
    n_per_language: Optional[int] = 100,
    seed: int = 42,
    input_language: Optional[str] = None,
):
    prompt = _load_super_glue_prompt("rte")
    rows = []
    for language_index, language in enumerate(XNLI_LANGUAGES):
        if not _language_is_selected(language, input_language):
            continue
        task_rows = load_dataset(XNLI_DATASET_PATH, language, split="train")
        binary_rows = [
            {
                **row,
                "label": row["label"] == 0,
            }
            for row in task_rows
            if row["label"] in (0, 2)
        ]
        sampled_rows = _sample_balanced_binary_rows(
            binary_rows,
            n_per_language,
            seed + language_index,
        )
        rows.extend(
            _make_xnli_binary_example(language, row, prompt)
            for row in sampled_rows
        )

    split_rows = _split_balanced_binary_rows(rows, seed)
    return DatasetDict({
        split_name: Dataset.from_list(split_rows[split_name])
        for split_name in ("train", "dev", "test")
    })


def build_super_glue_binary_instruction_dataset(
    n_per_task: Optional[int] = 100,
    seed: int = 42,
    input_language: Optional[str] = None,
):
    if input_language is not None and not _language_is_selected("en", input_language):
        return DatasetDict({
            split_name: Dataset.from_list([])
            for split_name in ("train", "dev", "test")
        })
    rows = []
    for task_index, task in enumerate(SUPER_GLUE_BINARY_TASKS):
        prompt = _load_super_glue_prompt(task)
        task_rows = load_dataset(SUPER_GLUE_DATASET_PATH, task, split="train")
        sampled_rows = _sample_balanced_binary_rows(
            list(task_rows),
            n_per_task,
            seed + task_index,
        )
        rows.extend(
            _make_super_glue_binary_example(task, row, prompt)
            for row in sampled_rows
        )

    split_rows = _split_balanced_binary_rows(rows, seed)
    return DatasetDict({
        split_name: Dataset.from_list(split_rows[split_name])
        for split_name in ("train", "dev", "test")
    })
