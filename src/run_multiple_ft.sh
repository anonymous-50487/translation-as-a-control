
#!/bin/bash

models=("llama-1b-base")
languages=("de+en" "de+fr" "en+fr")

for language in "${languages[@]}"; do
    for model in "${models[@]}"; do
        echo "Running experiments for language: $language, model: $model"

        echo "Running ft..."
        python run_sft_instruct.py \
            --model "$model" \
            --input_language "$language"

    done

done

