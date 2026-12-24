import json

import evaluate
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support


def load_results_dataframe(path: str) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        content = f.read().strip()

    if not content:
        return pd.DataFrame()

    try:
        loaded = json.loads(content)
    except json.JSONDecodeError:
        loaded = _load_partial_json_array(content)

    if isinstance(loaded, list):
        return pd.DataFrame(loaded)
    if isinstance(loaded, dict):
        return pd.DataFrame([loaded])
    return pd.DataFrame()


def _load_partial_json_array(content: str):
    decoder = json.JSONDecoder()
    start_index = content.find("[")
    if start_index == -1:
        return []

    items = []
    position = start_index + 1
    while position < len(content):
        while position < len(content) and content[position] in " \t\r\n,":
            position += 1

        if position >= len(content) or content[position] == "]":
            break

        try:
            item, next_position = decoder.raw_decode(content, position)
        except json.JSONDecodeError:
            break

        items.append(item)
        position = next_position

    return items


class CalculateMetrics:
    def __init__(self, results_df):
        self.results_df = results_df

    def calculate_metrics(self):
        if self.results_df.empty:
            return {
                "accuracy": None,
                "precision_macro": None,
                "recall_macro": None,
                "f1_score_macro": None,
                "precision_micro": None,
                "recall_micro": None,
                "f1_score_micro": None,
                "precision_no_moralization": None,
                "recall_no_moralization": None,
                "f1_score_no_moralization": None,
                "accuracy_no_moralization": None,
                "precision_moralization": None,
                "recall_moralization": None,
                "f1_score_moralization": None,
                "accuracy_moralization": None,
                "tp": 0,
                "fp": 0,
                "tn": 0,
                "fn": 0,
                "avg_confidence": None,
            }

        gold_labels = self.results_df["gold_label"]
        predicted_labels = self.results_df["predicted_label"]

        true_positives = int((gold_labels & predicted_labels).sum())
        false_positives = int((~gold_labels & predicted_labels).sum())
        true_negatives = int((~gold_labels & ~predicted_labels).sum())
        false_negatives = int((gold_labels & ~predicted_labels).sum())

        acc = evaluate.load("accuracy")
        precision = evaluate.load("precision")
        recall = evaluate.load("recall")
        f1 = evaluate.load("f1")

        accuracy = acc.compute(references=gold_labels, predictions=predicted_labels)["accuracy"]
        precision_macro = precision.compute(references=gold_labels, predictions=predicted_labels, average="macro")["precision"]
        recall_macro = recall.compute(references=gold_labels, predictions=predicted_labels, average="macro")["recall"]
        f1_score_macro = f1.compute(references=gold_labels, predictions=predicted_labels, average="macro")["f1"]
        precision_micro = precision.compute(references=gold_labels, predictions=predicted_labels, average="micro")["precision"]
        recall_micro = recall.compute(references=gold_labels, predictions=predicted_labels, average="micro")["recall"]
        f1_score_micro = f1.compute(references=gold_labels, predictions=predicted_labels, average="micro")["f1"]

        class_precision, class_recall, class_f1, _ = precision_recall_fscore_support(
            gold_labels,
            predicted_labels,
            labels=[False, True],
            zero_division=0,
        )
        class_accuracies = []
        for class_label in [False, True]:
            class_gold_labels = gold_labels == class_label
            class_predicted_labels = predicted_labels == class_label
            class_accuracies.append((class_gold_labels == class_predicted_labels).mean())

        avg_confidence = self.results_df["confidence"].mean() if "confidence" in self.results_df.columns else None

        return {
            "accuracy": accuracy,
            "precision_macro": precision_macro,
            "recall_macro": recall_macro,
            "f1_score_macro": f1_score_macro,
            "precision_micro": precision_micro,
            "recall_micro": recall_micro,
            "f1_score_micro": f1_score_micro,
            "precision_no_moralization": class_precision[0],
            "recall_no_moralization": class_recall[0],
            "f1_score_no_moralization": class_f1[0],
            "accuracy_no_moralization": class_accuracies[0],
            "precision_moralization": class_precision[1],
            "recall_moralization": class_recall[1],
            "f1_score_moralization": class_f1[1],
            "accuracy_moralization": class_accuracies[1],
            "tp": true_positives,
            "fp": false_positives,
            "tn": true_negatives,
            "fn": false_negatives,
            "avg_confidence": avg_confidence,
        }