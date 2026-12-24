# Translation as a Control: Separating Language from Data Effects in Multilingual Moralization Detection

This repository provides the full source code, model predictions, and supplementary results to the paper: Translation as a Control: Separating Language from Data Effects in Multilingual Moralization Detection.

Please feel free to send us an e-mail (ANONYMOUS) about any questions, comments and feedback.

This README gives an overview of the project and the repository. Everything needed to run the code and reproduce our experiments is described in the [technical documentation](./DOCUMENTATION.md).

## What Is in This Repository?

| What | Where |
| --- | --- |
| The English and French data, the English and French translations of the German test data, and the labels of all German data | [data/](./data/) |
| The predictions of every model on every test text | [results/recognition/test-150+test/](./results/recognition/test-150+test/) |
| Scores of all models (e.g. macro-F1) | [results/recognition/](./results/recognition/) (`metrics.csv`) |
| Figures and tables of the paper | [results/recognition/figs/](./results/recognition/figs/), [results/recognition/iaa/](./results/recognition/iaa/) |
| Further analyses (why the languages differ) with their figures and tables | [src/analysis/](./src/analysis/), [results/](./results/) |
| The instructions (prompts) given to the language models | [prompts/](./prompts/) |
| The code for training, evaluating and translating | [src/](./src/) |

## Where Does the Data Come From?

The English and French data are part of this repository. The German data cannot be shared here for licensing reasons:

- The **German test data** is published as the Moralization Corpus by the Leibniz Institute for the German Language (IDS): http://corpora.ids-mannheim.de/repo/moralization-corpus/. Downloading it requires a free registration.
- The **German training and development data** is not publicly available at the time of submission.

For the same reason, the German texts are removed from all files in this repository. Their labels, IDs and the model predictions on them are included. Section [1.2 of the technical documentation](./DOCUMENTATION.md#12-get-and-prepare-dataset) explains how to add the German texts back in.

## Citation

TODO: Citation

## Use of AI

Claude Code (Anthropic), with Claude Opus 5.5 at medium reasoning effort, was used to assist with the code in this repository: implementation, documentation, refactoring, and repository cleanup.
