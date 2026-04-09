# LLaDA-8B-Instruct Usage Guide

This document is converted from `record.txt` and covers environment setup, model download, web inference, and evaluation.

## 1. Environment Setup

It is recommended to create an isolated Conda environment.

```bash
conda create -n llada python=3.12 -y
conda activate llada
```

Install the base dependencies:

```bash
pip install transformers==4.38.2 torch torchvision torchaudio gradio==6.11.0
```

## 2. Download the Model

Download the model to your local machine:

- Hugging Face: https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct

## 3. Hardware Requirement

- GPU memory requirement: around 24 GB

## 4. Web Inference

Run Gradio web inference:

```bash
python app.py
```

## 5. Model Evaluation

Install evaluation dependencies:

```bash
pip install lm_eval==0.4.11 accelerate==1.13.0
```

Before running evaluation, set `model_path` in `eval.py` (or the corresponding config) to your local model path.

You can run evaluation via script (for example, `run_eval.sh`):

```bash
bash run_eval.sh
```

You can configure evaluation arguments such as:

- `task` (for example, `mmlu`)
- `limit` (to limit the number of evaluation samples)

For more arguments, refer to the `lm_eval` documentation.