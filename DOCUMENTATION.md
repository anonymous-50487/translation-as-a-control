# Technical Documentation

This document describes how to set up the environment, prepare the data and reproduce the experiments, predictions and analyses of the paper *Translation as a Control: Separating Language from Data Effects in Multilingual Moralization Detection*. For an overview of the project, see the [README](./README.md).

## Table of Contents
- [1. How to Run the Code](#1-how-to-run-the-code)
	- [1.1 Requirements](#11-requirements)
	- [1.2 Get and Prepare Dataset](#12-get-and-prepare-dataset)
	- [1.3 Prompts](#13-prompts)
	- [1.4 Model and Dataset Paths](#14-model-and-dataset-paths)
	- [1.5 Dataset Creation: Translate German Texts](#15-dataset-creation-translate-german-texts)
	- [1.6 Data Statistics](#16-data-statistics)
	- [1.7 Fine-Tune Models](#17-fine-tune-models)
		- [1.7.1 Encoders](#171-encoders)
		- [1.7.2 Causal LMs](#172-causal-lms)
		- [1.7.3 Run Multiple Fine-Tuning Experiments](#173-run-multiple-fine-tuning-experiments)
		- [1.7.4 Balanced Fine-Tuning Experiment](#174-balanced-fine-tuning-experiment)
	- [1.8 Recognition Experiments](#18-recognition-experiments)
		- [1.8.1 Run Multiple Recognition Experiments](#181-run-multiple-recognition-experiments)
	- [1.9 IAA Experiments](#19-iaa-experiments)
- [2. Predictions](#2-predictions)
- [3. Visualizations and Tables](#3-visualizations-and-tables)
- [4. Analysis](#4-analysis)


## 1. How to Run the Code
### 1.1 Requirements
- Python 3.11

To run the scripts in this repository, ensure you have the required packages and modules installed. You can find them listed in the [requirements.txt](requirements.txt) file. Create a virtual environment and install the requirements using the following command:

```
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the Python scripts from the `src` directory so that their relative paths
resolve correctly:

```bash
cd src
```

### 1.2 Get and Prepare Dataset
Before running any experiments you have to get the dataset first. For licensing reasons, the dataset is distributed in three parts:

| Part | Splits | Availability |
| --- | --- | --- |
| English and French data, incl. the English and French machine translations of the German test data (`de->en`, `de->fr`) | en/fr: train, dev, test, test-150; `de->en`/`de->fr`: test, test-150 | Included in this repository: [data/multilingual_moralization_corpus_en_fr.json](./data/multilingual_moralization_corpus_en_fr.json) |
| German test data | test, test-150 | Moralization Corpus: http://corpora.ids-mannheim.de/repo/moralization-corpus/ |
| German training and development data | train, dev | Not publicly available at the time of submission. |

The German records in [data/multilingual_moralization_corpus_en_fr.json](./data/multilingual_moralization_corpus_en_fr.json) contain the IDs, splits, genres and labels, but their `text` and `meta_data` fields are empty. Likewise, `original_text_de` and `meta_data` are empty in the translated records. [src/prepare_dataset.py](./src/prepare_dataset.py) adds the German texts back in via the `text_id` (see below).

> Note: For data protection reasons, a one-time and free registration for accessing the German Reference Corpus via COSMAS or KorAP is required in order to download the German data.

After downloading the German data, extract its JSON files into `data/de/moralization_corpus/`. Then run [src/prepare_dataset.py](./src/prepare_dataset.py) from the `src` directory:

```bash
python prepare_dataset.py
```

The script fills the German texts into the released corpus by `text_id` and writes all files the experiments use to `data/prepared/`. The paths are defined in [src/model_data_paths.py](./src/model_data_paths.py):

| File | Used by |
| --- | --- |
| `multilingual_moralization_corpus.json` | Full corpus of all languages in the released format: analysis and statistics notebooks |
| `{de,en,fr,de->en,de->fr}_moralization_dataset.json` | One file per language in the format used in the experiments: recognition and encoder fine-tuning |
| `moralization_dataset_instruct.json` | Instruction data for fine-tuning the causal LMs: [src/instruction_dataset.py](./src/instruction_dataset.py) |

| Parameter | Default | Description |
| --- | --- | --- |
| `--release` | `../data/multilingual_moralization_corpus_en_fr.json` | Released corpus. |
| `--german` | all `*.json` files in `../data/de/moralization_corpus/` | German JSON files (test data, and train/dev if available). |
| `--repeat_counts` | `../data/instruct_repeat_counts.csv` | Class-balancing oversampling factor (`repeat_count`) of every training text of the causal LMs, as used in our experiments. |
| `--prompt` | `../prompts/short_en_logit.yaml` | Prompt used for the classification instructions. |
| `--output_dir` | paths in `model_data_paths.py` | Optional different output directory. |

### 1.3 Prompts
The prompt templates used for recognition and translation are stored in the [./prompts](./prompts/) directory.

For moralization recognition, the available prompt variants are:

- [short_en.yaml](./prompts/short_en.yaml): classifies whether a text contains a moralization and returns the Boolean label together with a textual explanation. This is used for the models that are not run locally.
- [short_en_logit.yaml](./prompts/short_en_logit.yaml): classifies a text and returns only `True` or `False`. This is the default prompt used by [src/run_recognition.py](./src/run_recognition.py) and for the local models.
- [short_en_logit_no_question.yaml](./prompts/short_en_logit_no_question.yaml): equivalent label-only prompt without the final question, for the decision model experiment, where the question is provided in a separate field in the code.

The prompt used for machine translation is [translation.yaml](./prompts/translation.yaml). It translates German text into a target language.

To use a different recognition prompt, pass its path to `run_recognition.py` with the `--prompt` option. The structured response formats for the OpenAI and Anthropic APIs are defined in [output_format_openai_short_en.py](./prompts/output_format_openai_short_en.py) and [output_format_anthropic_short_en.py](./prompts/output_format_anthropic_short_en.py), respectively.


### 1.4 Model and Dataset Paths

The model abbreviations and input dataset paths used by the scripts are defined
in [src/model_data_paths.py](./src/model_data_paths.py). Use the abbreviations
from `model_paths` with the `--model` parameter; do not pass the full Hugging
Face model name or checkpoint path unless the script has been adapted for it.

### 1.5 Dataset Creation: Translate German Texts
The code used to create the translations of the German data is available in the repository. You do not need to run this code because the dataset already includes the translations. The code is only used for the reproduction of our experiments.

To reproduce our translations, open [src/translate_texts.ipynb](./src/translate_texts.ipynb) and configure the
variables in its first cell before running the submission cells. The notebook
uses the OpenAI Batch API and requires an API key.

| Variable | Default | Description |
| --- | --- | --- |
| `model` | `gpt-5.6-luna` | OpenAI model used for translation. |
| `output_language` | `French` | Target language name inserted into the prompt. |
| `output_language_short` | `fr` | Target-language code used in output paths. |
| `input_file_path` | `../data/prepared/de_moralization_dataset.json` | Source dataset (written by [prepare_dataset.py](#12-get-and-prepare-dataset)). |
| `output_file_path` | `../data/de->fr/machine_translated/de->fr_moralization_dataset_test.json` | Destination for translations and batch metadata. |
| `split` | `test` | Dataset split to translate. |
| `max_retries` | `5` | Maximum retries used by notebook retry logic. |
| `max_new_tokens` | `512` | Maximum completion tokens per translation. |
| `openai_api_key` | empty | Your OpenAI API key. Keep it out of committed files. |

After the batch reaches `completed`, run the notebook's pull cell to write the
translated dataset.

### 1.6 Data Statistics
Run [src/visualization/data_stats.ipynb](./src/visualization/data_stats.ipynb)
to calculate and visualize corpus statistics.

### 1.7 Fine-Tune Models
The raw outputs/predictions of all our experiments can be found here [./results/recognition/test-150+test/](./results/recognition/test-150+test/).
#### 1.7.1 Encoders

[src/run_sft_encoders.py](./src/run_sft_encoders.py) fine-tunes an encoder for
binary moralization classification.

| Parameter | Default | Description |
| --- | --- | --- |
| `--model` | `roberta` | Model abbreviation from `model_paths`. |
| `--input_language` | `multi` | Language or language group: for example `de`, `en`, `fr`, `de+en`, or `multi` (for combination of de, en and fr). |
| `--max_length` | `512` | Maximum tokenized sequence length. |

Example:

```bash
python run_sft_encoders.py --model roberta --input_language de --max_length 512
```

#### 1.7.2 Causal LMs

[src/run_sft_instruct.py](./src/run_sft_instruct.py) instruction-tunes a causal
language model. `--data_instances_per_language` must contain one value for
each dataset listed in `--dataset`. For this paper, only the `morcorp_classification` dataset was used. The right parameters for the reproduction of the experiments of this paper are already pre-configured.

| Parameter | Default | Description |
| --- | --- | --- |
| `--model` | `llama-1b-base` | Causal-LM abbreviation from `model_paths`. |
| `--dataset` | `morcorp_classification` | One or more datasets: `morcorp_instruct`, `morcorp_generation`, `morcorp_classification`, `villanova-instruct`, `lima-x`, `lima-x-en-prompt`, `super-glue-binary`, or `xnli`. |
| `--input_language` | `none` | Language such as `de`, `en`, `de+fr`, or `fr`; omit it to use all available languages. |
| `--data_instances_per_language` | `15000` | Number of instances per language and split for each selected dataset. |
| `--max_length` | `512` | Maximum tokenized sequence length. |
| `--max_eval_instances` | `none` | Optional maximum size of each MorCorp evaluation split. |
| `--eval_mode` | `classification` | Evaluation mode: `classification`, `generation`, or `none`. |
| `--seed` | `42` | Random seed for sampling, training, and evaluation. |
| `--use_multiple_gpus` | disabled | Enable DeepSpeed model sharding across GPUs. |

Example:

```bash
python run_sft_instruct.py --model llama-1b-base --input_language de+en \
	--dataset morcorp_classification --data_instances_per_language 15000
```

#### 1.7.3 Run Multiple Fine-Tuning Experiments

[src/run_multiple_ft.sh](./src/run_multiple_ft.sh) defines the model and
language combinations in the `models` and `languages` arrays:

```bash
bash run_multiple_ft.sh
```

#### 1.7.4 Balanced Fine-Tuning Experiment

Tests whether the translation shift of the multi models follows the
language or the moralization share of each language's training data. Both
fine-tuning scripts accept `--train_condition`:

| Value | Training data |
| --- | --- |
| `full` (default) | Original training split (main experiments). |
| `balanced` | Every genre of every language downsampled to `--target_share` moralizations (default 0.3). Genres that would keep fewer than `--min_genre_moralizations` (default 30) moralizations are pooled. |
| `size_control` | Original moralization share and genre mix, with the same number of training texts per language as `balanced`. |

For `balanced` and `size_control`, [run_sft_instruct.py](./src/run_sft_instruct.py)
samples unique texts uniformly instead of applying the class-balancing
`repeat_count` oversampling of the main runs. The selection is implemented in
[src/balanced_training_data.py](./src/balanced_training_data.py); running it
prints the per-genre data check and writes
[results/balanced_finetuning/train_composition.csv](./results/balanced_finetuning/train_composition.csv).
[src/run_balanced_ft.sh](./src/run_balanced_ft.sh) trains mmbert-base and
llama-1b-base in both conditions and runs inference. The analysis is in
[src/analysis/balanced_finetuning.ipynb](./src/analysis/balanced_finetuning.ipynb).

```bash
python balanced_training_data.py
bash run_balanced_ft.sh
```

### 1.8 Recognition Experiments

[src/run_recognition.py](./src/run_recognition.py) runs inference and calculates
metrics for benchmark, cross-lingual fine-tuning, and translation experiments.

| Parameter | Default | Description |
| --- | --- | --- |
| `--model` | required | Model abbreviation from `model_paths`. |
| `--input_language` | `de` | Dataset key, such as `de`, `en`, `fr`, `de->en`, or `de->fr`. |
| `--test_split` | `test-150+test` | Split: `test-150`, `test`, or `test-150+test`. |
| `--prompt` | `../prompts/short_en_logit.yaml` | Prompt template path. |
| `--generation_mode` | `logit` | Causal-LM scoring mode: `logit` or `generation`. `logit` is used for local models, `generation` for api models. |
| `--generation_output_format` | `auto` | Generated-output parser: `auto`, `json`, or `simple`. |
| `--output_format` | none | Structured-output schema path for supported API models. |
| `--output_dir_path` | `../results/recognition` | Directory for predictions and metrics. |
| `--resume_results` | disabled | Resume an existing inference results file. |
| `--api_key` | none | API or Hugging Face API key for remote models. |

Example:

```bash
python run_recognition.py --model xlm-roberta-ft-de \
	--input_language de --test_split test-150+test
```

For remote models, provide the relevant API key without committing it to the
repository. For causal LMs, use `--generation_mode generation` when the model
should generate an answer instead of comparing `True` and `False` token logits.

#### 1.8.1 Run Multiple Recognition Experiments

[src/run_multiple_experiments.sh](./src/run_multiple_experiments.sh) runs the
model, language, and split combinations declared in its arrays:

```bash
bash run_multiple_experiments.sh
```

### 1.9 IAA Experiments

Open [src/visualization/iaa.ipynb](./src/visualization/iaa.ipynb), set the
`language` variable, and complete the `annotator_mappings` dictionary before
running the remaining cells. The notebook loads the `test-150` split for the
selected language and calculates inter-annotator agreement.


## 2. Predictions
The raw outputs/predictions of all our experiments can be found here [./results/recognition/test-150+test/](./results/recognition/test-150+test/).
Our calculated metrics for the subsets test, test-150 and the combined test-150+test (reported in paper) can be found in the following files: [./results/recognition/test/metrics.csv](./results/recognition/test/metrics.csv), [./results/recognition/test-150/metrics.csv](./results/recognition/test-150/metrics.csv), and [./results/recognition/test-150+test/metrics.csv](./results/recognition/test-150+test/metrics.csv).

For licensing reasons, the `text` field is empty in the prediction files for German input (`*_de.json`), as is the `German` column of [results/translation_flips/flip_candidates.csv](./results/translation_flips/flip_candidates.csv). To reproduce our evaluation, add the German texts back in via the `text_id` (see [1.2](#12-get-and-prepare-dataset)).

## 3. Visualizations and Tables
All of our visualizations and tables of the benchmark, translation, and cross-lingual results are available in the directory [./results/recognition/figs/](./results/recognition/figs/). The IAA visualizations are available in the directory [./results/recognition/iaa/](./results/recognition/iaa/).

## 4. Analysis

The analyses done for our paper are Jupyter notebooks in
[src/analysis/](./src/analysis/).

| Notebook | Question | Output |
|  --- | --- | --- |
|  [disentangling.ipynb](./src/analysis/disentangling.ipynb) | Is the gap between languages caused by the language of the input or by the data (texts, annotation, genre)? Logistic mixed-effects models on the correctness of every prediction, native vs. translated data. | [results/disentangling/](./results/disentangling/) |
| [proportions.ipynb](./src/analysis/proportions.ipynb) | Why does the share of moralizations differ between languages? Genres, DiMi retrieval and individual annotators; projection of the adjudicated protocol of test-150 to the full data. | [results/proportions/](./results/proportions/) |
| [finetuned_vs_prompted.ipynb](./src/analysis/finetuned_vs_prompted.ipynb) | Why do small fine-tuned models beat large prompted LLMs? Precision, recall and predicted share vs. gold, scaling, degenerate models. | [results/finetuned_vs_prompted/](./results/finetuned_vs_prompted/) |
| [translation_flips.ipynb](./src/analysis/translation_flips.ipynb) | Why do predictions change under translation? Flip rates, flips expected under independence, DiMi entries added in translation, translation errors. | [results/translation_flips/](./results/translation_flips/) |
| [balanced_finetuning.ipynb](./src/analysis/balanced_finetuning.ipynb) | Do the fine-tuned multi models learn the language or the moralization share of its training data? Balanced vs. size-control fine-tuning (see [1.7.4](#174-balanced-fine-tuning-experiment)). | [results/balanced_finetuning/](./results/balanced_finetuning/) |
| [moral_vocabulary.ipynb](./src/analysis/moral_vocabulary.ipynb) | Does moral vocabulary raise false positives for models and human annotators? | [results/moral_vocabulary/](./results/moral_vocabulary/) |

**Requirements.** Besides [requirements.txt](requirements.txt), [disentangling.ipynb](./src/analysis/disentangling.ipynb)
fits the mixed-effects models in R via `rpy2` and needs an R installation with the packages `lme4` and `emmeans`:

```r
install.packages(c("lme4", "emmeans"))
```

**DiMi.** Several analyses count morality-indicating words of the Dictionary of Moral-Indicating Words (DiMi;
Becker et al., 2026). The lemmatised dictionaries are in [data/dimi/](./data/dimi/); loading and matching are implemented in
[src/analysis/dimi_utils.py](./src/analysis/dimi_utils.py) and shared by all notebooks. We use a corrected version of the
full dictionary: 32 entries that result from translation or lemmatisation errors (e.g. en *would* ← *Würde* 'dignity',
fr *avoir* ← *aurait* ← *Würde*) are removed. They are documented, with their source entry and an explanation, in
[data/dimi/dimi_errors.csv](./data/dimi/dimi_errors.csv).

**Annotators.** Agreement and annotator analyses use test-150.
([iaa.ipynb](./src/visualization/iaa.ipynb), [proportions.ipynb](./src/analysis/proportions.ipynb),
[moral_vocabulary.ipynb](./src/analysis/moral_vocabulary.ipynb)).
