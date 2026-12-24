import argparse
import json
import os


import evaluate
import numpy as np
import plotly.graph_objects as go

from pathlib import Path
from datasets import Dataset, DatasetDict
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from model_data_paths import input_paths, model_paths
from language_selection import selected_languages
from balanced_training_data import (
    DEFAULT_MIN_GENRE_MORALIZATIONS,
    DEFAULT_TARGET_SHARE,
    TRAIN_CONDITIONS,
    condition_tag,
    select_train_text_ids_for_languages,
    write_report,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="roberta",
        help="RoBERTa model abbreviation. Full model paths are in model_data_paths.py.",
    )
    parser.add_argument(
        "--input_language",
        type=str,
        default="multi",
        help="Input language as ISO 639-1 code (e.g., 'de' for German).",
    )
    parser.add_argument("--max_length", type=int, default=512, help="Maximum tokenized sequence length")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for training and for the training-data selection.")
    parser.add_argument(
        "--train_condition",
        choices=TRAIN_CONDITIONS,
        default="full",
        help="Training data: `full` (main experiments), `balanced` (every genre of every language downsampled "
        "to --target_share moralizations), or `size_control` (unbalanced, same size per language as `balanced`).",
    )
    parser.add_argument("--target_share", type=float, default=DEFAULT_TARGET_SHARE, help="Moralization share for --train_condition balanced/size_control.")
    parser.add_argument("--resume", action="store_true", default=False, help="Continue from the latest checkpoint in the output directory if there is one; otherwise start from scratch.")
    parser.add_argument("--min_genre_moralizations", type=int, default=DEFAULT_MIN_GENRE_MORALIZATIONS, help="Genres keeping fewer moralizations after balancing are pooled.")
    return parser.parse_args()


args = parse_args()
model_name = model_paths[args.model]
model_path = Path(model_name)
model_tag = (
    model_path.parent.name
    if model_path.name.startswith("checkpoint-")
    else model_path.name if model_path.is_absolute() else model_name.replace("/", "-")
)


def load_minimal_records(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return [
        {
            "text_id": row["text_id"],
            "split": row["split"],
            "text": row["text"],
            "label": int(bool(row["contains_moralization"])),
        }
        for row in data
    ]


languages = selected_languages(args.input_language)
if args.input_language == "multi":
    records_by_language = {
        language: load_minimal_records(path)
        for language, path in input_paths.items()
        if language in languages and path
    }
else:
    records_by_language = {
        language: load_minimal_records(input_paths[language])
        for language in languages
    }
languages = [language for language in input_paths if language in languages and input_paths[language]]

train_composition = None
if args.train_condition != "full":
    train_text_ids, train_composition = select_train_text_ids_for_languages(
        languages,
        args.train_condition,
        seed=args.seed,
        target_share=args.target_share,
        min_genre_moralizations=args.min_genre_moralizations,
    )
    records_by_language = {
        language: [
            row for row in records
            if row["split"] != "train" or row["text_id"] in train_text_ids[language]
        ]
        for language, records in records_by_language.items()
    }

selected_splits = {}
for split_name in ("train", "dev", "test-150"):
    split_parts = []
    for language in languages:
        language_split = Dataset.from_list([
            row for row in records_by_language[language] if row["split"] == split_name
        ])
        split_parts.append(language_split)
    selected_splits[split_name] = Dataset.from_list([
        row for split_part in split_parts for row in split_part
    ])

ds = DatasetDict({
    "train": selected_splits["train"],
    "dev": selected_splits["dev"],
    "test": selected_splits["test-150"],
})

tokenizer = AutoTokenizer.from_pretrained(model_name)


def preprocess_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=args.max_length)


tokenized_ds = ds.map(preprocess_function, batched=True)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

accuracy = evaluate.load("accuracy")
f1 = evaluate.load("f1")
precision = evaluate.load("precision")
recall = evaluate.load("recall")


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return {
        "accuracy": accuracy.compute(predictions=predictions, references=labels)["accuracy"],
        "f1_macro": f1.compute(predictions=predictions, references=labels, average="macro")["f1"],
        "f1_micro": f1.compute(predictions=predictions, references=labels, average="micro")["f1"],
        "precision_macro": precision.compute(predictions=predictions, references=labels, average="macro")["precision"],
        "precision_micro": precision.compute(predictions=predictions, references=labels, average="micro")["precision"],
        "recall_macro": recall.compute(predictions=predictions, references=labels, average="macro")["recall"],
        "recall_micro": recall.compute(predictions=predictions, references=labels, average="micro")["recall"],
    }


model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    id2label={0: "no_moralization", 1: "moralization"},
    label2id={"no_moralization": 0, "moralization": 1},
    trust_remote_code=True,
)

training_args = TrainingArguments(
    output_dir=str(Path(__file__).resolve().parent.parent / "models" / args.input_language / f"{model_tag}-sft-morcorp-10epochs{condition_tag(args.train_condition, args.target_share)}"),
    seed=args.seed,
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=10,
    weight_decay=0.01,
    warmup_steps=20,
    eval_strategy="steps",
    eval_steps=200,
    logging_strategy="steps",
    logging_steps=200,
    save_strategy="steps",
    save_steps=200,
    save_total_limit=1,
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    greater_is_better=True,
)

output_dir = Path(training_args.output_dir)
output_dir.mkdir(parents=True, exist_ok=True)
if train_composition is not None:
    write_report(train_composition, output_dir / "train_composition.json")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_ds["train"],
    eval_dataset=tokenized_ds["dev"],
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

print({split: len(tokenized_ds[split]) for split in tokenized_ds.keys()})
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


eval_points = [
    {
        "step": entry["step"],
        "epoch": entry.get("epoch"),
        "eval_f1_macro": entry["eval_f1_macro"],
    }
    for entry in trainer.state.log_history
    if "eval_f1_macro" in entry and "step" in entry
]
with open(output_dir / "eval_f1_macro_curve.json", "w", encoding="utf-8") as f:
    json.dump(eval_points, f, ensure_ascii=False, indent=2)

if eval_points:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[point["step"] for point in eval_points],
            y=[point["eval_f1_macro"] for point in eval_points],
            mode="lines+markers",
            name="eval_f1_macro",
        )
    )
    fig.update_layout(
        title="Eval macro F1 over training steps",
        xaxis_title="step",
        yaxis_title="eval_f1_macro",
        template="plotly_white",
    )
    fig.write_image(str(output_dir / "eval_f1_macro_curve.svg"))
