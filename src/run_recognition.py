import argparse
import json
import os
import pandas as pd
import tqdm


from calculate_metrics import CalculateMetrics
from model_data_paths import input_paths, model_paths

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def parse_args():
    parser = argparse.ArgumentParser(description="Run inference.")
    parser.add_argument("--model", type=str, required=True, help="Model abbreviation. Full model paths in model_data_paths.py.")
    parser.add_argument("--input_language", type=str, default="de", help="Input language as ISO 639-1 code (e.g., 'de' for German, 'en' for English).")
    parser.add_argument("--test_split", type=str, default="test-150+test", help="Test split to use for inference. Options: 'test-150', 'test', or 'test-150+test'.")
    parser.add_argument("--prompt", type=str, default="../prompts/short_en_logit.yaml", help="Path to the prompt for inference.")
    parser.add_argument("--generation_mode", type=str, default="logit", choices=["logit", "generation"], help="How to score a causal LM: 'logit' compares True/False token log-probs; 'generation' decodes a normal text completion.")
    parser.add_argument("--generation_output_format", type=str, default="auto", choices=["auto", "json", "simple"], help="How to parse generated output for causal LM inference. 'json' expects a JSON object with contains_moralization, 'simple' expects a raw True/False answer, and 'auto' tries JSON first then simple.")
    parser.add_argument("--output_format", type=str, default=None, help="Path to the output format for inference. Only availabe for some models.")
    parser.add_argument("--output_dir_path", type=str, default="../results/recognition", help="Path to directory to save the inference results.")
    parser.add_argument("--resume_results", action="store_true", default=False, help="Resume from the default results file if provided.")
    parser.add_argument("--api_key", type=str, default=None, help="API key (for closed-source models) or hf api.")
    return parser.parse_args()

args = parse_args()

predicted_label_translation = {
    True: True,
    False: False,
    "moralization": True,
    "no_moralization": False,
}

with open(input_paths.get(args.input_language, ""), "r") as f:
    test_data = json.load(f)

if isinstance(test_data, list):
    data_df = pd.DataFrame(test_data)
else:
    data_df = pd.DataFrame(test_data)


def filter_split(dataframe: pd.DataFrame, split_name: str):
    if "split" not in dataframe.columns:
        return dataframe

    if split_name == "test-150+test":
        return dataframe[dataframe["split"].isin(["test-150", "test"])]

    return dataframe[dataframe["split"] == split_name]

# Determine which inference and metric evaluations to run.
inference_splits = [args.test_split]
if args.test_split == "test-150+test":
    metric_splits = ["test-150", "test", "test-150+test"]
else:
    metric_splits = [args.test_split]

if args.output_dir_path is None:
    args.output_dir_path = os.path.join(SCRIPT_DIR, "../results/recognition")

os.makedirs(args.output_dir_path, exist_ok=True)
output_dir_path = args.output_dir_path if os.path.isabs(args.output_dir_path) else os.path.join(SCRIPT_DIR, args.output_dir_path)
os.makedirs(output_dir_path, exist_ok=True)

def save_results(results_frame: pd.DataFrame, output_path: str):
    results = results_frame.to_dict(orient="records")
    with open(output_path, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

if "roberta" in args.model or "mmbert" in args.model:
    from model_bundles import ModelBundleRoBERTa
    model_bundle = ModelBundleRoBERTa(model_path=model_paths.get(args.model), input_language=args.input_language)
elif "jev" in args.model:
    from model_bundles import ModelBundleJEV
    model_bundle = ModelBundleJEV(
        model_path=model_paths.get(args.model),
        prompt_path=args.prompt,
        input_language=args.input_language,
        output_format_path=args.output_format,
        api_key=args.api_key
    )
elif "hf-api" in args.model:
    from model_bundles import ModelBundleOpenSourceHFAPI
    model_bundle = ModelBundleOpenSourceHFAPI(
        model_path=model_paths.get(args.model),
        prompt_path=args.prompt,
        input_language=args.input_language,
        output_format_path=args.output_format or os.path.join(
            SCRIPT_DIR, "../prompts/output_format_openai_short_en.py"
        ),
        api_key=args.api_key,
    )
elif "openai" in args.model:
    from model_bundles import ModelBundleOpenAI
    model_bundle = ModelBundleOpenAI(
        model_path=model_paths.get(args.model),
        prompt_path=args.prompt,
        output_format_path=args.output_format or os.path.join(
            SCRIPT_DIR, "../prompts/output_format_openai_short_en.py"
        ),
        input_language=args.input_language,
        api_key=args.api_key,
    )
elif "anthropic" in args.model:
    from model_bundles import ModelBundleAnthropic
    model_bundle = ModelBundleAnthropic(
        model_path=model_paths.get(args.model),
        prompt_path=args.prompt,
        output_format_path=args.output_format or os.path.join(
            SCRIPT_DIR, "../prompts/output_format_anthropic_short_en.py"
        ),
        input_language=args.input_language,
        api_key=args.api_key,
    )
elif ("mistral" in args.model 
      or "llama" in args.model
      or "qwen" in args.model
      or "cohere" in args.model):
    from model_bundles import ModelBundleOpenSource
    model_bundle = ModelBundleOpenSource(
        model_path=model_paths.get(args.model),
        prompt_path=args.prompt,
        input_language=args.input_language,
        generation_mode=args.generation_mode,
        output_parse_format=args.generation_output_format,
    )
else:
    raise ValueError(f"Unsupported model: {args.model}")


# Run inference and metrics calculation for each requested split.
for split_name in inference_splits:
    test_df = filter_split(data_df, split_name)
    results_df = pd.DataFrame(columns=["text_id", "text", "gold_label", "predicted_label", "confidence", "explanation", "raw_output"])
    split_output_dir = os.path.join(output_dir_path, split_name)
    os.makedirs(split_output_dir, exist_ok=True)
    results_path = os.path.join(split_output_dir, f"inference_results_{args.model}_{args.input_language}.json")

    if args.resume_results and os.path.exists(results_path):
        resume_path = results_path
        with open(resume_path, "r", encoding="utf-8") as f:
            resumed_results = json.load(f)
        if not isinstance(resumed_results, list):
            raise ValueError(f"Resume results must contain a JSON list: {resume_path}")
        results_df = pd.DataFrame(resumed_results, columns=results_df.columns)
        save_results(results_df, results_path)

    for index, row in tqdm.tqdm(test_df.iterrows(), total=len(test_df), desc=split_name):
        text_id = row["text_id"]
        if text_id in set(results_df["text_id"]):
            continue
        input_text = row["text"]
        gold_label = row["contains_moralization"]

        label, confidence, explanation, raw_output = model_bundle.predict_and_parse(input_text)
        results_df.loc[len(results_df)] = [text_id, input_text, gold_label, predicted_label_translation.get(label, label), confidence, explanation, raw_output]
        save_results(results_df, results_path)

    save_results(results_df, results_path)
    print("Inference results saved to:", results_path)

    for metric_split in metric_splits:
        metric_df = results_df
        if metric_split != "test-150+test":
            metric_ids = set(filter_split(data_df, metric_split)["text_id"])
            metric_df = results_df[results_df["text_id"].isin(metric_ids)].reset_index(drop=True)

        metrics_calculator = CalculateMetrics(metric_df)
        metrics = metrics_calculator.calculate_metrics()
        metrics_output_dir = os.path.join(output_dir_path, metric_split)
        os.makedirs(metrics_output_dir, exist_ok=True)
        metrics_path = os.path.join(metrics_output_dir, "metrics.csv")
        if os.path.exists(metrics_path) and os.path.getsize(metrics_path) > 0:
            current_metrics_df = pd.read_csv(metrics_path)
        else:
            current_metrics_df = pd.DataFrame()

        new_metrics_row = pd.DataFrame([
            {
                "model": args.model,
                "input_language": args.input_language,
                "accuracy": metrics["accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_score_macro": metrics["f1_score_macro"],
                "precision_micro": metrics["precision_micro"],
                "recall_micro": metrics["recall_micro"],
                "f1_score_micro": metrics["f1_score_micro"],
                "precision_no_moralization": metrics["precision_no_moralization"],
                "recall_no_moralization": metrics["recall_no_moralization"],
                "f1_score_no_moralization": metrics["f1_score_no_moralization"],
                "accuracy_no_moralization": metrics["accuracy_no_moralization"],
                "precision_moralization": metrics["precision_moralization"],
                "recall_moralization": metrics["recall_moralization"],
                "f1_score_moralization": metrics["f1_score_moralization"],
                "accuracy_moralization": metrics["accuracy_moralization"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "tn": metrics["tn"],
                "fn": metrics["fn"],
                "avg_confidence": metrics["avg_confidence"],
            }
        ])
        if not current_metrics_df.empty:
            current_metrics_df = current_metrics_df[
                ~(
                    (current_metrics_df["model"] == args.model)
                    & (current_metrics_df["input_language"] == args.input_language)
                )
            ]
        combined_metrics_df = pd.concat([current_metrics_df, new_metrics_row], ignore_index=True)
        combined_metrics_df.to_csv(metrics_path, index=False)
        print("Metrics updated and saved to:", metrics_path)
