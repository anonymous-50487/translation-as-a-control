import json
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def best_checkpoint(run_dir):
    """Best checkpoint of a Trainer run (load_best_model_at_end); run_dir itself if not trained yet."""
    checkpoints = [name for name in os.listdir(run_dir) if name.startswith("checkpoint-")] if os.path.isdir(run_dir) else []
    if not checkpoints:
        return run_dir
    latest = max(checkpoints, key=lambda name: int(name.rsplit("-", 1)[-1]))
    with open(os.path.join(run_dir, latest, "trainer_state.json"), "r", encoding="utf-8") as file:
        best = json.load(file).get("best_model_checkpoint")
    return os.path.join(run_dir, os.path.basename(best)) if best else os.path.join(run_dir, latest)


language_mapping = {
    "de": "German",
    "en": "English",
    "fr": "French",
    "it": "Italian",
}

# Written by prepare_dataset.py (see DOCUMENTATION.md, section 1.2).
PREPARED_DATA_DIR = os.path.join(SCRIPT_DIR, "../data/prepared")

input_paths = {
    "de": os.path.join(PREPARED_DATA_DIR, "de_moralization_dataset.json"),
    "en": os.path.join(PREPARED_DATA_DIR, "en_moralization_dataset.json"),
    "fr": os.path.join(PREPARED_DATA_DIR, "fr_moralization_dataset.json"),
    "it": "",
    "de->en": os.path.join(PREPARED_DATA_DIR, "de->en_moralization_dataset.json"),
    "de->fr": os.path.join(PREPARED_DATA_DIR, "de->fr_moralization_dataset.json"),
    "de->it": "",
}

# Full corpus of all languages in the released format (analysis notebooks).
corpus_path = os.path.join(PREPARED_DATA_DIR, "multilingual_moralization_corpus.json")
# Instruction data for fine-tuning the causal LMs (instruction_dataset.py).
instruct_dataset_path = os.path.join(PREPARED_DATA_DIR, "moralization_dataset_instruct.json")

model_paths = {
    ### Classification models: ###
    # Fine-tuned Encoders
    "xlm-roberta-base": "FacebookAI/xlm-roberta-base",
    "xlm-roberta-ft-de": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/de/FacebookAI-xlm-roberta-base-finetuned-base_params")),
    "xlm-roberta-ft-en": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/en/FacebookAI-xlm-roberta-base-finetuned-base_params")),
    "xlm-roberta-ft-fr": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/fr/FacebookAI-xlm-roberta-base-finetuned-base_params")),
    "xlm-roberta-ft-de+en": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/de+en/FacebookAI-xlm-roberta-base-sft-morcorp-10epochs")),
    "xlm-roberta-ft-de+fr": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/de+fr/FacebookAI-xlm-roberta-base-sft-morcorp-10epochs")),
    "xlm-roberta-ft-en+fr": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/en+fr/FacebookAI-xlm-roberta-base-sft-morcorp-10epochs")),
    "xlm-roberta-ft-multi": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/multi/FacebookAI-xlm-roberta-base-finetuned-base_params")),
    "mmbert-base": "jhu-clsp/mmBERT-base",
    "mmbert-ft-de": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/de/jhu-clsp-mmBERT-base-sft-morcorp-10epochs")),
    "mmbert-ft-en": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/en/jhu-clsp-mmBERT-base-sft-morcorp-10epochs")),
    "mmbert-ft-fr": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/fr/jhu-clsp-mmBERT-base-sft-morcorp-10epochs")),
    "mmbert-ft-de+en": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/de+en/jhu-clsp-mmBERT-base-sft-morcorp-10epochs")),
    "mmbert-ft-de+fr": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/de+fr/jhu-clsp-mmBERT-base-sft-morcorp-10epochs")),
    "mmbert-ft-en+fr": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/en+fr/jhu-clsp-mmBERT-base-sft-morcorp-10epochs")),
    "mmbert-ft-multi": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/multi/jhu-clsp-mmBERT-base-sft-morcorp-10epochs")),
    # Balanced fine-tuning experiment (run_balanced_ft.sh)
    "mmbert-ft-multi-balanced30": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/multi/jhu-clsp-mmBERT-base-sft-morcorp-10epochs-balanced30")),
    "mmbert-ft-multi-sizecontrol30": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/multi/jhu-clsp-mmBERT-base-sft-morcorp-10epochs-sizecontrol30")),

    ### Models with logits: ###
    # Fine-tuned Causal LMs
    "llama-1b-base": "meta-llama/Llama-3.2-1B",
    "llama-1b-ft-de": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/de/llama-1b-base-sft-morcorp_classification-1epochs-v12")),
    "llama-1b-ft-en": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/en/llama-1b-base-sft-morcorp_classification-1epochs-v12")),
    "llama-1b-ft-fr": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/fr/llama-1b-base-sft-morcorp_classification-1epochs-v12")),
    "llama-1b-ft-de+en": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/de+en/llama-1b-base-sft-morcorp_classification-1epochs-v12")),
    "llama-1b-ft-de+fr": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/de+fr/llama-1b-base-sft-morcorp_classification-1epochs-v12")),
    "llama-1b-ft-en+fr": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/en+fr/llama-1b-base-sft-morcorp_classification-1epochs-v12")),
    "llama-1b-ft-multi": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/multi/llama-1b-base-sft-morcorp_classification-1epochs-v12")),
    # Balanced fine-tuning experiment (run_balanced_ft.sh)
    "llama-1b-ft-multi-balanced30": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/multi/llama-1b-base-sft-morcorp_classification-1epochs-v12-balanced30")),
    "llama-1b-ft-multi-sizecontrol30": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/multi/llama-1b-base-sft-morcorp_classification-1epochs-v12-sizecontrol30")),
    "llama-8b-base": "meta-llama/Llama-3.1-8B",
    "llama-8b-ft-de": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/de/llama-8b-base-sft-morcorp_classification-1epochs-v12")),
    "llama-8b-ft-en": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/en/llama-8b-base-sft-morcorp_classification-1epochs-v12")),
    "llama-8b-ft-fr": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/fr/llama-8b-base-sft-morcorp_classification-1epochs-v12")),
    "llama-8b-ft-de+en": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/de+en/llama-8b-base-sft-morcorp_classification-1epochs-v12")),
    "llama-8b-ft-de+fr": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/de+fr/llama-8b-base-sft-morcorp_classification-1epochs-v12")),
    "llama-8b-ft-en+fr": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/en+fr/llama-8b-base-sft-morcorp_classification-1epochs-v12")),
    "llama-8b-ft-multi": best_checkpoint(os.path.join(SCRIPT_DIR, "../models/multi/llama-8b-base-sft-morcorp_classification-1epochs-v12")),

    # Small Instruction-tuned multimodal LMs
    "llama-1b-instruct": "meta-llama/Llama-3.2-1B-Instruct",
    "llama-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
    "llama-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "llama-70b-instruct-hf-api": "meta-llama/Llama-3.3-70B-Instruct:ovhcloud", #*
    "cohere-8b-instruct": "CohereLabs/aya-expanse-8b",
    "mistral-7b-instruct": "mistralai/Mistral-7B-Instruct-v0.3",
    "qwen-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
    "qwen-14b-instruct": "Qwen/Qwen2.5-14B-Instruct",

    ### Models with structured output: ###
    # Larger Instruction-tuned multimodal LMs
    "cohere-111b-instruct-hf-api": "CohereLabs/c4ai-command-a-03-2025:cohere",
    #*

    # MoE multimodal LMs --> more parameters but less active at a time!
    "openai-120b-instruct-hf-api": "openai/gpt-oss-120b:deepinfra",
    "llama-17b-16e-instruct-hf-api": "meta-llama/Llama-4-Scout-17B-16E-Instruct:deepinfra",
    "qwen-122b-instruct-hf-api": "Qwen/Qwen3.5-122B-A10B:deepinfra",
    

    # Closed models
    "openai-5-4-mini": "gpt-5.4-mini-2026-03-17",
    "anthropic-haiku-4-5": "claude-haiku-4-5-20251001",
    "typesafe-ai-jev": "jev-latest"
}