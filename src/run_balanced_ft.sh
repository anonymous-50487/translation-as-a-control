#!/bin/bash
# Balanced fine-tuning experiment
set -e

conditions=("balanced" "size_control")
MODELS_DIR=../models/multi

for condition in "${conditions[@]}"; do
    tag="${condition//_/}30"   # balanced -> balanced30, size_control -> sizecontrol30

    if [ -f "$MODELS_DIR/jhu-clsp-mmBERT-base-sft-morcorp-10epochs-$tag/eval_f1_macro_curve.json" ]; then
        echo "Skipping mmbert-base ($condition): already trained"
    else
        echo "Fine-tuning mmbert-base ($condition)..."
        python run_sft_encoders.py --model mmbert-base --input_language multi --train_condition "$condition" --resume
    fi

    if [ -f "$MODELS_DIR/llama-1b-base-sft-morcorp_classification-1epochs-v12-$tag/loss_curve.json" ]; then
        echo "Skipping llama-1b-base ($condition): already trained"
    else
        echo "Fine-tuning llama-1b-base ($condition)..."
        python run_sft_instruct.py --model llama-1b-base --train_condition "$condition" --resume
    fi
done

# Inference
models=(
    "mmbert-ft-multi-balanced30"
    "mmbert-ft-multi-sizecontrol30"
    "llama-1b-ft-multi-balanced30"
    "llama-1b-ft-multi-sizecontrol30"
)
languages=("de" "de->en" "de->fr" "en" "fr")

for model in "${models[@]}"; do
    for language in "${languages[@]}"; do
        echo "Running recognition: $model on $language"
        python run_recognition.py --model "$model" --input_language "$language" --test_split "test-150+test"
    done
done