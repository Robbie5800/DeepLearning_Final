# Quantifying the Efficiency-Accuracy Trade-off in Constrained Intent Classification

## Overview

This project investigates the trade-off between classification performance and computational efficiency in natural language processing. Specifically, it compares a lightweight multilayer perceptron (MLP) using TF-IDF features against DistilBERT, a pretrained transformer architecture, on the Banking77 intent classification dataset.

The objective is to determine whether a simpler neural network can provide competitive classification performance while reducing computational requirements, particularly when labeled training data is limited.

## Dataset

This project uses the [Banking77 dataset](https://huggingface.co/datasets/PolyAI/banking77), introduced by Casanueva et al. (2020).

- Total examples: 13,083
- Intent classes: 77
- License: CC BY 4.0
- Full training set: 8,502 examples
- Reduced training set: 1,700 examples
- Validation set: 1,501 examples
- Test set: 3,080 examples

The original training dataset was divided using stratified sampling. The official test dataset was preserved for final evaluation.

Normalized text overlap checks found no overlap between the training, validation and test sets.

## Models

### TF-IDF Multilayer Perceptron

- Word-level TF-IDF: unigrams and bigrams
- Character-level TF-IDF: 3–5 character n-grams
- Total input features: 16,000
- Hidden layer: 512 neurons
- Activation: ReLU
- Batch normalization
- Dropout: 0.3
- Optimizer: AdamW
- Learning rate: 0.0005
- Batch size: 32
- Maximum epochs: 30
- Early stopping patience: 3
- Trainable parameters: 8,233,037

### DistilBERT

- Pretrained checkpoint: distilbert/distilbert-base-uncased
- Transformer layers: 6
- Hidden dimension: 768
- Maximum sequence length: 128
- Optimizer: AdamW
- Learning rate: 0.00003
- Learning rate schedule: cosine decay with 10% warmup
- Batch size: 32
- Primary training budget: 3 epochs
- Trainable parameters: 67,012,685

## Experimental Design

Both architectures were evaluated under two training data conditions:

- 20% of the available training data
- 100% of the available training data

Each condition was evaluated using three random seeds: 42, 1337 and 2026.

Two hyperparameter configurations were evaluated for each architecture using the full training set and validation performance. The selected configurations were then held constant across the primary experiments.

A total of 12 primary experiments, four hyperparameter tuning runs and two supplementary extended-training experiments were conducted.

## Results

### Classification Performance

Results represent the mean across three independent training seeds.

| Model | Training Data | Macro-F1 | Accuracy | F1 Standard Error |
|---|---:|---:|---:|---:|
| MLP | 20% | 0.80866 | 0.80898 | 0.00106 |
| DistilBERT | 20% | 0.31079 | 0.36537 | 0.01125 |
| MLP | 100% | 0.90776 | 0.90736 | 0.00136 |
| DistilBERT | 100% | 0.81527 | 0.82825 | 0.00662 |

### Computational Efficiency

| Model | Training Data | CPU Time (ms/query) | Training Time (s) |
|---|---:|---:|---:|
| MLP | 20% | 0.49638 | 31.36 |
| DistilBERT | 20% | 41.19110 | 16.19 |
| MLP | 100% | 0.49809 | 164.40 |
| DistilBERT | 100% | 42.24875 | 53.71 |

CPU inference was benchmarked using 1,000 test queries, a batch size of 32, two CPU threads and three timing repetitions. Text preprocessing was included in the measurements.

Under the primary experimental conditions, the MLP achieved:

- 87.71% fewer trainable parameters.
- Approximately 83–85 times lower observed CPU inference time.
- Higher test Macro-F1 in both training data conditions.
- Lower variability across training seeds.

### Statistical Analysis

Stratified bootstrap resampling was performed using 2,000 iterations to estimate 95% confidence intervals.

| Training Data | MLP Macro-F1 Advantage | 95% Confidence Interval |
|---|---:|---:|
| 20% | 0.49787 | [0.48524, 0.51134] |
| 100% | 0.09249 | [0.08291, 0.10245] |

Both paired confidence intervals exclude zero, providing evidence of an MLP performance advantage under the evaluated training configurations, conditional on the trained models.

### Extended Training Analysis

An additional experiment investigated the effect of increasing DistilBERT's training budget from 3 to 15 epochs.

These supplementary results use validation Macro-F1 and a single random seed (42).

| Training Budget | 20% Data | 100% Data |
|---|---:|---:|
| 3 epochs | 0.30835 | 0.80734 |
| 15 epochs | 0.80362 | 0.91624 |

Extended training substantially improved DistilBERT's performance, suggesting that its original training budget was insufficient. This experiment also changed the associated learning rate schedule.

These results are supplementary and are not included in the primary test performance comparison.

## Repository Structure

| File | Description |
|---|---|
| 01_data_preparation.ipynb | Dataset loading, inspection and splitting |
| 02_mlp_baseline.ipynb | MLP training and evaluation |
| 03_distilbert.ipynb | Primary DistilBERT experiments |
| 04_distilbert_ablation.ipynb | Extended training analysis |
| 05_evaluation.ipynb | Statistical analysis, error analysis and visualization |
| config.json | Dataset revision, random seeds and split indices |
| requirements.txt | Python dependencies |
| results/ | Experimental metrics, predictions and training histories |
| figures/ | Generated figures |

## Reproduction Instructions

### Environment

The experiments were developed and executed using Google Colab and PyTorch.

A GPU runtime is recommended for model training. A CPU runtime is sufficient for data preparation and statistical evaluation.

Clone the repository:

```bash
git clone <repository-url>
cd banking77-intent-classification
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

### Execution

Open the notebooks in Google Colab and mount Google Drive when prompted.

The notebooks use the following project directory:

```text
/content/drive/MyDrive/banking77
```

Place the provided configuration and saved results in this directory, preserving the repository's folder structure.

Execute the notebooks in numerical order:

1. 01_data_preparation.ipynb
2. 02_mlp_baseline.ipynb
3. 03_distilbert.ipynb
4. 04_distilbert_ablation.ipynb
5. 05_evaluation.ipynb

To reproduce the analysis without retraining the models, use the provided configuration and saved prediction files and execute the evaluation notebook directly.

The dataset and pretrained model revisions are recorded in the project configuration and results files. Random seeds and stratified split indices are retained to improve reproducibility.

Exact numerical reproducibility may vary across hardware and software environments.

## Limitations

- Evaluation is limited to a single English-language banking intent classification dataset.
- Only three training seeds were evaluated per primary experimental condition.
- Hyperparameter tuning was limited to two configurations per architecture.
- The primary architectures used different training-duration budgets.
- Extended training was evaluated using one seed and validation data only.
- CPU hardware equivalence across Colab sessions was not verified.
- Inference measurements represent amortized batched inference rather than individual request latency.

## Conclusion

Under the original experimental configurations, the TF-IDF MLP achieved higher classification performance while requiring substantially fewer parameters and lower observed CPU inference time.

However, supplementary experiments demonstrated that extended training can significantly improve DistilBERT's classification performance. These findings highlight the importance of considering training budgets, model complexity and deployment requirements when selecting an architecture for constrained intent classification.

## AI Usage

Generative AI tools, including ChatGPT and Gemini, were used to assist with project organization, implementation, statistical analysis, visualization, documentation and proposal development.

AI-assisted experimental decisions and generated implementations should be reviewed and validated against the actual code and experimental outputs.

## References

Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., & Vulić, I. (2020). Efficient Intent Detection with Dual Sentence Encoders.

Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.
