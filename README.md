# ClarityLM

**ClarityLM** is an experimental large language model fine-tuning project built using TinyLlama-1.1B-Chat, Hugging Face Transformers, and Parameter-Efficient Fine-Tuning (PEFT).

The project explores how pretrained language models can be adapted for instruction-following tasks using **QLoRA**, combining 4-bit quantization with Low-Rank Adaptation (LoRA) to reduce GPU memory requirements.

ClarityLM is developed and experimented with in Google Colab using PyTorch.

[Companion RAG application](https://github.com/ulugbek-lab/ClarityLM-RAG) · [Fine-tuning notebook](ClarityLM.ipynb) · [Developer portfolio](https://chris-portfolio-iota.vercel.app)

## Project Overview

The primary goal of ClarityLM is to understand and implement the fundamental stages of LLM development, from tokenization and model architecture to efficient fine-tuning and text generation.

The project covers:

- Loading and exploring pretrained causal language models
- Tokenization, token IDs, embeddings, and Transformer architecture
- 4-bit model quantization using BitsAndBytes
- Parameter-efficient fine-tuning using LoRA
- Supervised fine-tuning with instruction-response datasets
- Model inference and generation parameter configuration
- Comparing pretrained and fine-tuned model behavior

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Pretrained model loading and text generation |
| Hugging Face Datasets | Dataset loading and preprocessing |
| PEFT / LoRA | Parameter-efficient fine-tuning |
| TRL / SFTTrainer | Supervised fine-tuning |
| BitsAndBytes | 4-bit model quantization |
| Google Colab | Notebook development and GPU experimentation |
| LangDetect | Input language detection |

## Model Architecture

**Base Model:** [TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)

ClarityLM builds upon TinyLlama, a compact decoder-only Transformer language model with approximately 1.1 billion parameters.

The language-model pipeline follows:

```text
User Input
    ↓
Tokenizer
    ↓
Token IDs
    ↓
Embedding Layer
    ↓
Transformer Decoder Layers
    ↓
Language Modeling Head
    ↓
Next-Token Prediction
    ↓
Generated Response
```

The pretrained model is loaded with 4-bit quantization, reducing the memory required to store supported model weights.

## Fine-Tuning Approach

ClarityLM uses **QLoRA (Quantized Low-Rank Adaptation)**.

Instead of updating all parameters of TinyLlama, LoRA introduces small trainable matrices into selected attention projection layers while keeping the quantized base model frozen.

**LoRA configuration:**

| Parameter | Value |
|---|---|
| Rank (`r`) | 8 |
| LoRA Alpha | 16 |
| Target Modules | `q_proj`, `v_proj` |
| LoRA Dropout | 0.05 |
| Task Type | Causal Language Modeling |
| Quantization | 4-bit NF4 |
| Double Quantization | Enabled |

This approach reduces the number of trainable parameters and makes experimentation more practical on limited GPU hardware.

## Dataset

**Dataset:** [yahma/alpaca-cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned)

The notebook selects the first 7,000 examples from Alpaca Cleaned, then shuffles that subset with seed 42. This is not a random sample of the full dataset.

Each example contains an instruction, an optional input, and an expected response.

The data is formatted into instruction-response text for supervised fine-tuning.

## Training Configuration

| Setting | Value |
|---|---|
| Training Framework | TRL SFTTrainer |
| Per-device Batch Size | 1 |
| Gradient Accumulation | 4 |
| Effective Batch Size | 4 on one device |
| Configured Training Epochs | 2 |
| Checkpoint Strategy | Per epoch |
| Logging Interval | 30 steps |
| Training Method | LoRA / QLoRA |

Training uses next-token prediction loss and backpropagation to update the LoRA adapter parameters.

## Inference and Model Testing

The notebook includes experiments for generating responses using the pretrained model and loading the fine-tuned LoRA adapter.

A custom `ask_clarityLM()` function provides:

- Prompt preparation using an instruction-response format
- English-language input checking with LangDetect
- Text generation with configurable maximum output length
- Temperature and top-p sampling controls
- Response decoding and formatting

The project is experimental. Model responses may be inaccurate, and no production-level reliability guarantees are made.

## Recovered training evidence

The project owner identifies ClarityLM as the renamed Jaydari GPT project. The original checkpoint archive verifies the following training metrics; the separate ClarityLM-RAG adapter has not been independently hash-compared.

| Metric | Result |
| --- | ---: |
| Completed epochs / optimizer steps | 2 / 3,500 |
| First → last logged training loss | 1.4868 → 1.1513 |
| Relative reduction | 22.57% |
| First → last logged training token accuracy | 61.86% → 69.47% |
| Minimum logged training loss | 1.0598 |
| Saved adapter parameters | 1,126,400 |
| Adapter size | 2.16 MiB |
| Final logged cumulative tokens | 2,683,790 |

![Training loss](evaluation/training_loss.svg)

![Training token accuracy](evaluation/token_accuracy.svg)

[Detailed training report](evaluation/training_report.md) · [Metrics](evaluation/training_metrics.json) · [175 logged intervals](evaluation/training_history.json)

These are training metrics, not held-out validation or factual answer accuracy. The actual archive logs every 20 steps, whereas the historical notebook specifies 30. No base-model comparison score or RAG retrieval accuracy has been measured in the recovered evidence.

## Repository Structure

```text
ClarityLM/
├── README.md
├── ClarityLM.ipynb
└── evaluation/   # Recovered training metrics, history, report and charts
```

`ClarityLM.ipynb` contains the model-loading, dataset preparation, fine-tuning, saving, and inference experiments.

Trained adapter weights and dataset caches are not included in the repository.

## Getting Started

1. Open `ClarityLM.ipynb` in Google Colab.
2. Select a compatible GPU runtime.
3. Install the Python dependencies specified in the notebook.
4. Load the TinyLlama base model and tokenizer.
5. Prepare the Alpaca instruction dataset.
6. Configure quantization and LoRA.
7. Execute the supervised fine-tuning process.
8. Save the resulting adapter and evaluate generated responses.

The historical notebook installs unpinned dependencies. The original model card records several framework versions (see the training report); the complete dependency lock and hardware configuration are not established. Use a compatible CUDA runtime with Transformers, PyTorch, BitsAndBytes, Datasets, PEFT, TRL and LangDetect; check the installed SFTTrainer API before training.

The notebook sets BF16 computation and `bf16=True` despite comments suggesting FP16 for T4. Select the precision appropriate to the GPU and keep quantization compute dtype and training precision consistent (a T4 does not support native BF16 training). These are reproduction notes, not a claim that a revised training run has been verified.

## Evaluation and historical limitations

- The notebook itself has no retained training outputs. The original Jaydari GPT checkpoint archive has since been recovered and verifies two completed epochs and 3,500 optimizer steps. See the training evidence section below. Held-out evaluation remains unavailable.
- The training template spells its heading `### Intrsuctions:` while inference uses `### Instruction:`. This historical mismatch may affect behavior. Preserve the original notebook and adapter provenance; any future corrected training run should use a consistent template for training and inference and be evaluated separately.
- No independent validation set, retrieval benchmark or measured operational cost reduction is established by this repository.
- The adapter is not distributed here. Export the trusted adapter configuration, weights and tokenizer from the notebook and place them in the companion application's `clarityLM/` directory, or configure its `LLM_ADAPTER_PATH`. Exact provenance of a separately supplied adapter must be verified by its owner.
- QLoRA quantization is a training configuration; the companion RAG loader does not currently configure 4-bit inference.

## Project Status

**Experimental / Under Development**

ClarityLM is an ongoing learning and research project focused on understanding LLM fine-tuning, Transformer architecture, and efficient model adaptation.

Potential future improvements include more systematic evaluation, improved dataset preparation, reusable inference scripts, and a conversational interface.

## Acknowledgments

This project uses the open-source TinyLlama model, the Alpaca Cleaned dataset, and the Hugging Face machine learning ecosystem.
