
#!/bin/bash

models=(
    "qwen-14b-instruct"
    "llama-8b-ft-de"
    "llama-8b-ft-en"
    "llama-8b-ft-fr"
    "llama-8b-ft-de+en"
    "llama-8b-ft-de+fr"
    "llama-8b-ft-en+fr"
    "llama-8b-ft-multi"
)
languages=("de->fr" "de->en")
test_splits=("test-150+test")

for test_split in "${test_splits[@]}"; do
    for language in "${languages[@]}"; do
        for model in "${models[@]}"; do
            echo "Running experiments for test_split: $test_split, language: $language, model: $model"

            echo "Running recognition..."
            python run_recognition.py \
                --model "$model" \
                --input_language "$language" \
                --test_split "$test_split"
        done

    done

done