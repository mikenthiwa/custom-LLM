# custom-LLM

A character-level transformer language model built from scratch
using Python and PyTorch.

This project documents my journey towards understanding how
Large Language Models (LLMs) work internally, by implementing
their fundamental components step by step.

The objective is to understand the mathematics, architecture
and training process behind language models.

## Features

- Character-level tokenization
- Token embeddings
- Positional embeddings
- Causal self-attention
- Query, Key and Value projections
- Layer normalization
- Residual connections
- Feed-forward neural networks
- Next-token prediction
- Cross-entropy loss
- Backpropagation
- AdamW optimization
- Autoregressive text generation

## Model Architecture

The current model uses 32-dimensional embeddings and has 15,119
trainable parameters with the included corpus.

    Input Text
        ↓
    Tokenization
        ↓
    Token Embeddings + Positional Embeddings
        ↓
    Layer Normalization
        ↓
    Causal Self-Attention
        ↓
    Residual Connection
        ↓
    Layer Normalization
        ↓
    Feed-Forward Network
        ↓
    Residual Connection
        ↓
    Linear Output Layer
        ↓
    Next-Token Scores

## Project Structure

    custom-LLM/
    ├── data/
    │   └── corpus.txt
    ├── tests/
    ├── embeddings.py
    ├── prediction.py
    ├── tokenizer.py
    ├── train.py
    ├── transformer.py
    ├── requirements.txt
    ├── README.md
    └── .gitignore

| File | Responsibility |
|------|----------------|
| tokenizer.py | Converts characters into token IDs and back |
| embeddings.py | Creates trainable token embeddings |
| transformer.py | Implements attention and transformer operations |
| prediction.py | Produces next-token prediction scores |
| train.py | Handles training, loss calculation and text generation |
| data/corpus.txt | Contains the training dataset |
| tests/ | Contains unit tests for individual components |

## Getting Started

### Prerequisites

- Python 3.11 or later
- PyTorch
- NumPy

### Clone the repository

```bash
git clone https://github.com/mikenthiwa/custom-LLM.git
cd custom-LLM
```

### Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Train the model

```bash
python train.py --steps 300 --prompt "Daily " --new-tokens 80
```

### Run tests

```bash
python -m unittest discover -s tests -v
```

## How Training Works

The model learns by predicting the next character in a sequence.

For example, given the text `Daily Planet`, training pairs
can be constructed as follows.

    Input     D a i l y
    Target    a i l y [space]

Each training step performs the following operations.

1. Sample a batch of sequences from the training corpus.
2. Convert token IDs into embeddings.
3. Process embeddings through the transformer.
4. Generate prediction scores.
5. Calculate cross-entropy loss.
6. Compute gradients through backpropagation.
7. Update model parameters using AdamW.

## Experiment 1 — Initial Model

### Configuration

| Parameter | Value |
|-----------|-------|
| Vocabulary size | 47 |
| Embedding size | 4 |
| Context length | 16 |
| Batch size | 8 |
| Attention heads | 1 |
| Transformer blocks | 1 |
| Learning rate | 0.01 |
| Trainable parameters | 699 |
| Training corpus | 935 characters |

### Results after 1,000,000 training steps

| Metric | Value |
|--------|-------|
| Final training batch loss | 2.3454 |
| Fixed training-batch loss | 2.2331 |

### Generated text

Prompt — `Daily `

```text
Daily Eand and hind h herand hand hand hand hand hand hand hand hand hand hand hand ha
```

### Observations

Despite one million training steps, the model produces
repetitive text and struggles to learn the training corpus.

This experiment highlights the relationship between model
capacity, training duration, dataset size and prediction
quality.

The reported losses are measured on training data.
Generalization to unseen text has not yet been evaluated.

## Current Limitations

- Small training dataset
- Limited model capacity
- Single attention head
- Single transformer block
- Greedy text generation
- Model weights exist only during program execution
- No validation dataset

## Learning Roadmap

- [x] Character-level tokenizer
- [x] Token embeddings
- [x] Positional embeddings
- [x] Causal self-attention
- [x] Transformer block
- [x] Next-token prediction
- [x] Training and backpropagation
- [x] Text generation
- [x] Experiment with larger embedding dimensions
- [ ] Multi-head attention
- [ ] Multiple transformer blocks
- [ ] Model checkpointing
- [ ] Training and validation datasets
- [ ] Temperature-based sampling
- [ ] Larger training corpus

## Purpose

This is an educational project exploring the fundamental
building blocks of modern language models through practical
implementation and experimentation.
