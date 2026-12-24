import argparse
import json
import os
import random


import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn.functional as F
from torch.utils.data import Sampler
from tqdm import tqdm
from datasets import Dataset, DatasetDict

from pathlib import Path
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from model_data_paths import model_paths
from language_selection import language_group_name, selected_languages
from balanced_training_data import (
    DEFAULT_MIN_GENRE_MORALIZATIONS,
    DEFAULT_TARGET_SHARE,
    TRAIN_CONDITIONS,
    condition_tag,
    select_train_text_ids_for_languages,
    write_report,
)
from instruction_dataset import (
    _extract_single_turn,
    _normalize_language,
    build_lima_x_instruction_dataset,
    build_lima_x_en_prompt_instruction_dataset,
    build_super_glue_binary_instruction_dataset,
    build_xnli_instruction_dataset,
    build_villanova_instruction_dataset,
    build_morcorp_instruction_dataset,
)


def optional_int(value):
    if value.lower() == "none":
        return None
    return int(value)


def optional_language(value):
    if value.lower() == "none":
        return None
    return value.lower()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling, initialization, training, and evaluation.")

    # Common model and training options.
    parser.add_argument("--model", type=str, default="llama-1b-base", help="Causal-LM model abbreviation. Full model paths in model_data_paths.py.")
    parser.add_argument(
        "--dataset",
        nargs="+",
        choices=(
            "morcorp_instruct",
            "morcorp_generation",
            "morcorp_classification",
            "villanova-instruct",
            "lima-x",
            "lima-x-en-prompt",
            "super-glue-binary",
            "xnli",
        ),
        default=["morcorp_classification"],
        help="One or more datasets for SFT. MorCorp can be selected as `morcorp_generation` and/or `morcorp_classification`; `morcorp_instruct` selects both for backwards compatibility.",
    )
    parser.add_argument("--use_multiple_gpus", action="store_true", default=False, help="Shard the model across GPUs using DeepSpeed. Defaults to single-GPU training unless this flag is set.")
    parser.add_argument("--max_length", type=int, default=512, help="Maximum tokenized sequence length")
    parser.add_argument(
        "--input_language",
        type=optional_language,
        default=None,
        help="Language to use from each dataset (e.g. de, en, fr); `none` uses all languages.",
    )

    parser.add_argument(
        "--data_instances_per_language",
        type=optional_int,
        nargs="+",
        default=[15000],
        help="Number of instances per language and split for each dataset, in the same order as --dataset.",
    )
    parser.add_argument(
        "--max_eval_instances",
        type=int,
        default=None,
        help="Maximum number of instances in each MorCorp instruction evaluation split.",
    )
    parser.add_argument(
        "--eval_mode",
        choices=("classification", "generation", "none"),
        default="classification",
        help="Evaluation task to run; `none` evaluates both classification and generation.",
    )
    parser.add_argument(
        "--train_condition",
        choices=TRAIN_CONDITIONS,
        default="full",
        help="MorCorp training data: `full` (main experiments), `balanced` (every genre of every language "
        "downsampled to --target_share moralizations), or `size_control` (unbalanced, same size per "
        "language as `balanced`). `balanced` and `size_control` sample unique texts uniformly, without "
        "the class-balancing repeat_count oversampling of `full`.",
    )
    parser.add_argument("--target_share", type=float, default=DEFAULT_TARGET_SHARE, help="Moralization share for --train_condition balanced/size_control.")
    parser.add_argument("--resume", action="store_true", default=False, help="Continue from the latest checkpoint in the output directory if there is one; otherwise start from scratch.")
    parser.add_argument("--min_genre_moralizations", type=int, default=DEFAULT_MIN_GENRE_MORALIZATIONS, help="Genres keeping fewer moralizations after balancing are pooled.")

    return parser.parse_args()


args = parse_args()
eval_instruction_types = (
    None if args.eval_mode == "none" else (args.eval_mode,)
)

random.seed(args.seed)
np.random.seed(args.seed)

MODEL_NAME = model_paths.get(args.model)
MODEL_PATH = Path(MODEL_NAME)
MODEL_TAG = args.model.replace("/", "-")

if len(args.data_instances_per_language) != len(args.dataset):
    raise ValueError(
        "--data_instances_per_language must contain one value for each --dataset."
    )

selected_datasets = set(args.dataset)
if "morcorp_instruct" in selected_datasets:
    selected_datasets.update(("morcorp_generation", "morcorp_classification"))

train_text_ids, train_composition = None, None
if args.train_condition != "full":
    train_text_ids, train_composition = select_train_text_ids_for_languages(
        selected_languages(args.input_language),
        args.train_condition,
        seed=args.seed,
        target_share=args.target_share,
        min_genre_moralizations=args.min_genre_moralizations,
    )
morcorp_train_kwargs = {
    "train_text_ids": train_text_ids,
    "ignore_repeat_count": args.train_condition != "full",
}

dataset_parts = []
for dataset_index, dataset_name in enumerate(args.dataset):
    n_per_language = args.data_instances_per_language[dataset_index]

    if dataset_name == "villanova-instruct":
        dataset_parts.append(build_villanova_instruction_dataset(
            n_per_language=n_per_language,
            seed=args.seed,
            input_language=args.input_language,
        ))
    elif dataset_name == "lima-x":
        dataset_parts.append(build_lima_x_instruction_dataset(
            n_per_language=n_per_language,
            seed=args.seed,
            input_language=args.input_language,
        ))
    elif dataset_name == "lima-x-en-prompt":
        dataset_parts.append(build_lima_x_en_prompt_instruction_dataset(
            n_per_language=n_per_language,
            seed=args.seed,
            input_language=args.input_language,
        ))
    elif dataset_name == "morcorp_instruct":
        dataset_parts.append(build_morcorp_instruction_dataset(
            n_per_language=n_per_language,
            seed=args.seed,
            input_language=args.input_language,
            **morcorp_train_kwargs,
        ))
    elif dataset_name == "morcorp_generation":
        dataset_parts.append(build_morcorp_instruction_dataset(
            n_per_language=n_per_language,
            seed=args.seed,
            instruction_types=("generation",),
            input_language=args.input_language,
            **morcorp_train_kwargs,
        ))
    elif dataset_name == "morcorp_classification":
        dataset_parts.append(build_morcorp_instruction_dataset(
            n_per_language=n_per_language,
            seed=args.seed,
            instruction_types=("classification",),
            input_language=args.input_language,
            **morcorp_train_kwargs,
        ))
    elif dataset_name == "super-glue-binary":
        dataset_parts.append(build_super_glue_binary_instruction_dataset(
            n_per_task=n_per_language,
            seed=args.seed,
            input_language=args.input_language,
        ))
    elif dataset_name == "xnli":
        dataset_parts.append(build_xnli_instruction_dataset(
            n_per_language=n_per_language,
            seed=args.seed,
            input_language=args.input_language,
        ))

if not dataset_parts:
    raise ValueError("At least one dataset must be selected.")

morcorp_eval_ds = build_morcorp_instruction_dataset(
    n_per_language=None,
    max_test_dev_size=args.max_eval_instances,
    seed=args.seed,
    instruction_types=eval_instruction_types,
    input_language=args.input_language,
)

ds = DatasetDict({
    split: Dataset.from_list([
        row
        for dataset_part in dataset_parts
        for row in dataset_part[split]
    ]).shuffle(seed=args.seed + split_index)
    for split_index, split in enumerate(("train", "dev", "test"))
})


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


if selected_datasets:
    if tokenizer.eos_token_id is None:
        raise ValueError("Causal-LM SFT requires a tokenizer with an eos_token_id.")

    def build_causal_lm_example(prompt_ids, answer_ids):
        answer_ids = list(answer_ids)
        if not answer_ids or answer_ids[-1] != tokenizer.eos_token_id:
            answer_ids.append(tokenizer.eos_token_id)

        if len(answer_ids) >= args.max_length:
            answer_ids = answer_ids[:args.max_length]
            answer_ids[-1] = tokenizer.eos_token_id
            prompt_ids = []
        else:
            max_prompt_tokens = args.max_length - len(answer_ids)
            prompt_ids = list(prompt_ids[-max_prompt_tokens:])

        input_ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + answer_ids
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
            "prompt_length": len(prompt_ids),
        }

    def preprocess_causal_lm_sft(examples):
        outputs = []
        metadata = {
            "example_id": [],
            "language": [],
            "task": [],
            "gold_label": [],
            "reference": [],
        }
        has_chat_template = bool(getattr(tokenizer, "chat_template", None))

        for index, messages in enumerate(examples["messages"]):
            messages = _extract_single_turn(messages)
            if messages is None:
                continue

            last_message = messages[-1]
            if not isinstance(last_message, dict):
                continue
            if (last_message.get("role") or "").lower() != "assistant":
                continue

            answer = last_message.get("content", "")
            if not isinstance(answer, str) or not answer.strip():
                continue

            prompt_messages = messages[:-1]
            answer_token_ids = tokenizer(answer, add_special_tokens=False, return_attention_mask=False)["input_ids"]

            if has_chat_template:
                prompt = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
            else:
                prompt = "\n\n".join(f"{msg['role']}: {msg['content']}" for msg in prompt_messages)
                prompt += "\n\nassistant:"

            prompt_ids = tokenizer(prompt, add_special_tokens=False, return_attention_mask=False)["input_ids"]
            example = build_causal_lm_example(prompt_ids, answer_token_ids)
            outputs.append(example)

            example_id = examples.get("id", [None] * len(examples["messages"]))[index]
            if isinstance(example_id, str) and example_id.endswith("_instruct_classification"):
                task = "classification"
            elif isinstance(example_id, str) and example_id.endswith("_instruct_reproduction"):
                task = "generation"
            else:
                source_task = examples.get("task", [None] * len(examples["messages"]))[index]
                task = (
                    "classification"
                    if isinstance(source_task, str)
                    and (source_task.startswith("super_glue_") or source_task.startswith("xnli_"))
                    else "generation"
                )
            gold_label = examples.get("contains_moralization", [None] * len(examples["messages"]))[index]
            language = examples.get("language", ["unknown"] * len(examples["messages"]))[index]
            metadata["example_id"].append(example_id)
            metadata["language"].append(language or "unknown")
            metadata["task"].append(task)
            metadata["gold_label"].append(gold_label if isinstance(gold_label, bool) else None)
            metadata["reference"].append(answer)

        result = {
            "input_ids": [item["input_ids"] for item in outputs],
            "attention_mask": [item["attention_mask"] for item in outputs],
            "labels": [item["labels"] for item in outputs],
            "prompt_length": [item["prompt_length"] for item in outputs],
        }
        result.update(metadata)
        return result

    tokenized_ds = ds["train"].map(
        preprocess_causal_lm_sft,
        batched=True,
        remove_columns=ds["train"].column_names,
    )
    tokenized_morcorp_eval_ds = morcorp_eval_ds["dev"].map(
        preprocess_causal_lm_sft,
        batched=True,
        remove_columns=morcorp_eval_ds["dev"].column_names,
    )

    for dataset_name, dataset in (
        ("SFT", tokenized_ds),
        ("MorCorp evaluation", tokenized_morcorp_eval_ds),
    ):
        if len(dataset) == 0:
            raise ValueError(f"Causal-LM {dataset_name} dataset is empty.")
        for example in dataset.select(range(min(10, len(dataset)))):
            if not (
                len(example["input_ids"])
                == len(example["attention_mask"])
                == len(example["labels"])
            ):
                raise ValueError(f"Token/label length mismatch in {dataset_name} dataset.")
            if example["input_ids"][-1] != tokenizer.eos_token_id:
                raise ValueError(f"Example in {dataset_name} dataset does not end with EOS.")

    def causal_lm_data_collator(features):
        batch = {
            key: [feature[key] for feature in features]
            for key in ["input_ids", "attention_mask", "labels"]
        }

        max_len = max(len(seq) for seq in batch["input_ids"])

        for key in ["input_ids", "attention_mask", "labels"]:
            padded = []
            for seq in batch[key]:
                pad_len = max_len - len(seq)
                if key == "input_ids":
                    padded_seq = seq + [tokenizer.pad_token_id] * pad_len
                elif key == "attention_mask":
                    padded_seq = seq + [0] * pad_len
                else:
                    padded_seq = seq + [-100] * pad_len
                padded.append(padded_seq)
            batch[key] = padded

        return {
            key: torch.tensor(batch[key], dtype=torch.long)
            for key in ["input_ids", "attention_mask", "labels"]
        }

    data_collator = causal_lm_data_collator

    pad_added = False
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            pad_added = True

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
    )
    if pad_added:
        model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False


class BalancedStratifiedSampler(Sampler):
    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.seed = seed
        self.epoch = 0
        self.groups = {}
        for index in range(len(dataset)):
            group = (
                dataset[index].get("language", "unknown"),
                dataset[index].get("task", "generation"),
                dataset[index].get("gold_label"),
            )
            self.groups.setdefault(group, []).append(index)

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        self.epoch += 1

        group_items = list(self.groups.items())
        group_count = len(group_items)
        sampled_groups = []
        for _, indices in group_items:
            index_tensor = torch.tensor(indices, dtype=torch.long)
            order = torch.randperm(len(indices), generator=generator)
            sampled_groups.append(index_tensor[order].tolist())

        group_order = torch.randperm(group_count, generator=generator).tolist()
        tie_break_order = {
            group_index: order_index
            for order_index, group_index in enumerate(group_order)
        }
        sampled_indices = []
        used_counts = [0] * group_count
        total_examples = len(self.dataset)
        for position in range(total_examples):
            available_groups = [
                group_index
                for group_index, group in enumerate(sampled_groups)
                if used_counts[group_index] < len(group)
            ]
            group_index = max(
                available_groups,
                key=lambda index: (
                    (position + 1) * len(sampled_groups[index]) / total_examples
                    - used_counts[index],
                    -tie_break_order[index],
                ),
            )
            sampled_indices.append(sampled_groups[group_index][used_counts[group_index]])
            used_counts[group_index] += 1
        return iter(sampled_indices)


class BalancedMorCorpTrainer(Trainer):
    def _get_train_sampler(self, dataset=None):
        dataset = dataset if dataset is not None else self.train_dataset
        return BalancedStratifiedSampler(dataset, seed=self.args.seed)


def _score_classification_candidate(model, prompt_ids, candidate_text, device):
    candidate_ids = tokenizer(
        candidate_text,
        add_special_tokens=False,
        return_attention_mask=False,
    )["input_ids"]
    if not candidate_ids:
        raise ValueError(f"Could not tokenize classification candidate: {candidate_text}")

    candidate_tensor = torch.tensor([candidate_ids], dtype=torch.long, device=device)
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    full_input_ids = torch.cat((prompt_tensor, candidate_tensor), dim=1)
    full_attention_mask = torch.ones_like(full_input_ids)

    with torch.no_grad():
        outputs = model(
            input_ids=full_input_ids,
            attention_mask=full_attention_mask,
        )

    prompt_length = prompt_tensor.shape[1]
    candidate_logits = outputs.logits[
        :, prompt_length - 1:prompt_length - 1 + candidate_tensor.shape[1], :
    ]
    candidate_log_probs = F.log_softmax(candidate_logits, dim=-1)
    token_log_probs = candidate_log_probs.gather(
        2,
        candidate_tensor.unsqueeze(-1),
    ).squeeze(-1)
    return float(token_log_probs.sum().item())


def _classification_metrics(records):
    valid_records = [
        record
        for record in records
        if isinstance(record.get("gold_label"), bool)
        and isinstance(record.get("predicted_label"), bool)
    ]
    if not valid_records:
        return {}

    gold_labels = [record["gold_label"] for record in valid_records]
    predicted_labels = [record["predicted_label"] for record in valid_records]
    class_precision, class_recall, class_f1, _ = precision_recall_fscore_support(
        gold_labels,
        predicted_labels,
        labels=[False, True],
        zero_division=0,
    )
    class_accuracies = [
        sum(
            (gold == class_label) == (predicted == class_label)
            for gold, predicted in zip(gold_labels, predicted_labels)
        ) / len(gold_labels)
        for class_label in [False, True]
    ]
    true_positives = sum(gold and predicted for gold, predicted in zip(gold_labels, predicted_labels))
    false_positives = sum(not gold and predicted for gold, predicted in zip(gold_labels, predicted_labels))
    true_negatives = sum(not gold and not predicted for gold, predicted in zip(gold_labels, predicted_labels))
    false_negatives = sum(gold and not predicted for gold, predicted in zip(gold_labels, predicted_labels))

    return {
        "accuracy": accuracy_score(gold_labels, predicted_labels),
        "precision_macro": precision_recall_fscore_support(
            gold_labels, predicted_labels, average="macro", zero_division=0
        )[0],
        "recall_macro": precision_recall_fscore_support(
            gold_labels, predicted_labels, average="macro", zero_division=0
        )[1],
        "f1_score_macro": precision_recall_fscore_support(
            gold_labels, predicted_labels, average="macro", zero_division=0
        )[2],
        "precision_micro": precision_recall_fscore_support(
            gold_labels, predicted_labels, average="micro", zero_division=0
        )[0],
        "recall_micro": precision_recall_fscore_support(
            gold_labels, predicted_labels, average="micro", zero_division=0
        )[1],
        "f1_score_micro": precision_recall_fscore_support(
            gold_labels, predicted_labels, average="micro", zero_division=0
        )[2],
        "precision_no_moralization": class_precision[0],
        "recall_no_moralization": class_recall[0],
        "f1_score_no_moralization": class_f1[0],
        "accuracy_no_moralization": class_accuracies[0],
        "precision_moralization": class_precision[1],
        "recall_moralization": class_recall[1],
        "f1_score_moralization": class_f1[1],
        "accuracy_moralization": class_accuracies[1],
        "tp": int(true_positives),
        "fp": int(false_positives),
        "tn": int(true_negatives),
        "fn": int(false_negatives),
    }


class MorCorpTrainer(BalancedMorCorpTrainer):
    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        self.model.eval()
        device = next(self.model.parameters()).device
        loss_totals = {}
        prediction_records = []

        for index in tqdm(
            range(len(eval_dataset)),
            desc=f"Evaluating step {self.state.global_step}",
            total=len(eval_dataset),
            unit="example",
        ):
            row = eval_dataset[index]
            model_features = self.data_collator([row])
            model_features = {
                key: value.to(device)
                for key, value in model_features.items()
            }

            with torch.no_grad():
                outputs = self.model(**model_features)

            labels = model_features["labels"]
            token_loss = F.cross_entropy(
                outputs.logits[:, :-1, :].contiguous().view(-1, outputs.logits.size(-1)),
                labels[:, 1:].contiguous().view(-1),
                ignore_index=-100,
                reduction="sum",
            )
            token_count = (labels[:, 1:] != -100).sum().item()
            groups = ["all"]
            task = row.get("task", "unknown")
            language = row.get("language", "unknown")
            groups.extend([task, language, f"{task}_{language}"])
            for group in groups:
                group_total = loss_totals.setdefault(group, [0.0, 0])
                group_total[0] += token_loss.item()
                group_total[1] += token_count

            prompt_length = int(row.get("prompt_length", 0))
            prompt_ids = row["input_ids"][:prompt_length]
            if not prompt_ids:
                prompt_ids = row["input_ids"][:1]
            if task == "classification":
                true_logprob = _score_classification_candidate(
                    self.model,
                    prompt_ids,
                    "True",
                    device,
                )
                false_logprob = _score_classification_candidate(
                    self.model,
                    prompt_ids,
                    "False",
                    device,
                )
                predicted_label = true_logprob >= false_logprob
                confidence = float(
                    torch.softmax(
                        torch.tensor(
                            [false_logprob, true_logprob],
                            dtype=torch.float32,
                        ),
                        dim=0,
                    )[1 if predicted_label else 0].item()
                )
                generated_text = "True" if predicted_label else "False"
            else:
                prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                attention_tensor = torch.ones_like(prompt_tensor)
                with torch.no_grad():
                    generated_ids = self.model.generate(
                        input_ids=prompt_tensor,
                        attention_mask=attention_tensor,
                        max_new_tokens=max(1, args.max_length - len(prompt_ids)),
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                generated_text = tokenizer.decode(
                    generated_ids[0, prompt_tensor.shape[1]:],
                    skip_special_tokens=True,
                ).strip()
                predicted_label = None
                confidence = None

            prediction_records.append({
                "step": self.state.global_step,
                "example_id": row.get("example_id"),
                "language": language,
                "task": task,
                "gold_label": row.get("gold_label"),
                "reference": row.get("reference"),
                "prediction": generated_text,
                "predicted_label": predicted_label,
                "confidence": confidence,
            })

        metrics = {}
        for group, (loss_total, token_count) in loss_totals.items():
            if token_count:
                loss_value = loss_total / token_count
                metrics[f"{metric_key_prefix}_loss_{group}"] = loss_value
                if group == "all":
                    metrics[f"{metric_key_prefix}_loss"] = loss_value

        classification_records = [
            record for record in prediction_records
            if record["task"] == "classification"
        ]
        metric_groups = {"classification": classification_records}
        if len(selected_languages(args.input_language)) > 1 and not (
            selected_languages(args.input_language)
            == selected_languages("multi")
        ):
            metric_groups[
                f"classification_{language_group_name(args.input_language)}"
            ] = classification_records
        for language in sorted({record["language"] for record in classification_records}):
            metric_groups[f"classification_{language}"] = [
                record for record in classification_records
                if record["language"] == language
            ]
        for group, records in metric_groups.items():
            for name, value in _classification_metrics(records).items():
                metrics[f"{metric_key_prefix}_{group}_{name}"] = value

        prediction_dir = Path(self.args.output_dir) / "eval_predictions"
        prediction_dir.mkdir(parents=True, exist_ok=True)
        prediction_path = prediction_dir / f"eval_step_{self.state.global_step}.json"
        with open(prediction_path, "w", encoding="utf-8") as file:
            json.dump(prediction_records, file, ensure_ascii=False, indent=2)

        self.log(metrics)
        return metrics

deepspeed_config_path = Path(__file__).resolve().parent / "cluster_scripts" / "ds_zero3_bf16.json"
deepspeed_kwargs = {
    "deepspeed": str(deepspeed_config_path),
} if args.use_multiple_gpus else {}

mixed_precision_kwargs = {
    "bf16": False,
    "fp16": False,
} if not args.use_multiple_gpus else {
    "bf16": True,
    "fp16": False,
}

if "1b" in args.model:
    train_batch_size = 4
    eval_batch_size = 4
    eval_steps = 500
    warmup_steps = 150
else:
    train_batch_size = 1
    eval_batch_size = 1
    eval_steps = 2000
    warmup_steps = 500

dataset_tag = "_".join(args.dataset)
classification_metric_name = (
    "eval_classification_f1_score_macro"
    if len(selected_languages(args.input_language)) == len(selected_languages("multi"))
    else f"eval_classification_{_normalize_language(args.input_language)}_f1_score_macro"
)
if 1 < len(selected_languages(args.input_language)) < len(selected_languages("multi")):
    classification_metric_name = (
        f"eval_classification_{language_group_name(args.input_language)}_f1_score_macro"
    )
metric_for_best_model = (
    classification_metric_name
    if args.eval_mode in ("classification", "none")
    else "eval_loss"
)
training_args = TrainingArguments(
    output_dir=f"{Path(__file__).resolve().parent.parent / 'models'}/{args.input_language if args.input_language is not None else 'multi'}/{MODEL_TAG}-sft-{dataset_tag}-1epochs-v12{condition_tag(args.train_condition, args.target_share)}",
    learning_rate=1e-5,
    per_device_train_batch_size=train_batch_size,
    per_device_eval_batch_size=eval_batch_size,
    num_train_epochs=1,
    seed=args.seed,
    data_seed=args.seed,
    warmup_steps=warmup_steps,
    lr_scheduler_type="cosine",
    weight_decay=0.01,
    eval_strategy="steps",
    eval_steps=eval_steps,
    logging_strategy="steps",
    logging_steps=eval_steps,
    save_strategy="steps",
    save_steps=eval_steps,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model=metric_for_best_model,
    greater_is_better=True,
    **mixed_precision_kwargs,
    **deepspeed_kwargs,
)

output_dir = Path(training_args.output_dir)
output_dir.mkdir(parents=True, exist_ok=True)
if train_composition is not None:
    write_report(train_composition, output_dir / "train_composition.json")

trainer_class = MorCorpTrainer if any(
    dataset_name.startswith("morcorp_") for dataset_name in selected_datasets
) else BalancedMorCorpTrainer
trainer = trainer_class(
    model=model,
    args=training_args,
    train_dataset=tokenized_ds,
    eval_dataset=tokenized_morcorp_eval_ds,
    processing_class=tokenizer,
    data_collator=data_collator,
)

print({"train": len(tokenized_ds), "morcorp_eval": len(tokenized_morcorp_eval_ds)})

checkpoint_exists = any(output_dir.glob("checkpoint-*"))
if args.resume and checkpoint_exists:
    print(f"Resuming from the latest checkpoint in {output_dir}")
elif checkpoint_exists:
    print(f"Warning: {output_dir} already contains checkpoints from an earlier run; training from scratch. "
          "Delete the directory or pass --resume to continue the earlier run.")
trainer.train(resume_from_checkpoint=args.resume and checkpoint_exists)
tokenizer.save_pretrained(output_dir)
checkpoint_directories = list(output_dir.glob("checkpoint-*"))
if checkpoint_directories:
    latest_checkpoint = max(
        checkpoint_directories,
        key=lambda path: int(path.name.rsplit("-", 1)[-1]),
    )
    tokenizer.save_pretrained(latest_checkpoint)

def save_causal_lm_loss_curve(trainer: Trainer, output_path: Path):
    train_loss_points = []
    eval_loss_points = []

    for entry in trainer.state.log_history:
        step = entry.get("step")
        if step is None:
            continue

        if "loss" in entry:
            loss_value = entry.get("loss")
            if loss_value is None or isinstance(loss_value, str):
                try:
                    loss_value = float(loss_value)
                except (TypeError, ValueError):
                    continue
            if loss_value is None:
                continue
            train_loss_points.append(
                {
                    "step": step,
                    "epoch": entry.get("epoch"),
                    "loss": float(loss_value),
                }
            )

        if "eval_loss" in entry:
            eval_loss_value = entry.get("eval_loss")
            if eval_loss_value is None or isinstance(eval_loss_value, str):
                try:
                    eval_loss_value = float(eval_loss_value)
                except (TypeError, ValueError):
                    continue
            if eval_loss_value is None:
                continue
            eval_loss_points.append(
                {
                    "step": step,
                    "epoch": entry.get("epoch"),
                    "eval_loss": float(eval_loss_value),
                }
            )

    train_json_path = output_path / "loss_curve.json"
    eval_json_path = output_path / "eval_loss_curve.json"
    combined_svg_path = output_path / "loss_curve.svg"

    with open(train_json_path, "w", encoding="utf-8") as f:
        json.dump(train_loss_points, f, ensure_ascii=False, indent=2)

    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(eval_loss_points, f, ensure_ascii=False, indent=2)

    if not train_loss_points and not eval_loss_points:
        return

    fig = go.Figure()
    if train_loss_points:
        fig.add_trace(
            go.Scatter(
                x=[point["step"] for point in train_loss_points],
                y=[point["loss"] for point in train_loss_points],
                mode="lines+markers",
                name="train_loss",
            )
        )
    if eval_loss_points:
        fig.add_trace(
            go.Scatter(
                x=[point["step"] for point in eval_loss_points],
                y=[point["eval_loss"] for point in eval_loss_points],
                mode="lines+markers",
                name="eval_loss",
            )
        )

    fig.update_layout(
        title="Training and evaluation loss over steps",
        xaxis_title="step",
        yaxis_title="loss",
        template="plotly_white",
    )
    fig.write_image(str(combined_svg_path))


save_causal_lm_loss_curve(trainer, output_dir)
