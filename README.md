# ⚖️ Case-law Citation Helper via Model Merging

A research-oriented project that builds a **specialized legal assistant** by combining multiple fine-tuned language model adapters into a single workflow. The system is designed to support **case-law citation understanding and legal reasoning** by training domain experts on complementary legal tasks and then attempting to merge their knowledge into one unified model.

Rather than presenting a generic chatbot, this project explores a more technical objective: how to turn a strong base LLM into a **multi-competence legal model** through **parameter-efficient fine-tuning** and **adapter merging**.

## 🚀 Project Overview

The project starts from **Meta-Llama-3.1-8B-Instruct** and adapts it to legal tasks using **LoRA (Low-Rank Adaptation)** with the **Unsloth** framework for faster and more memory-efficient training.

Two specialized adapters are trained:

- **Expert 1 — CaseHOLD**: focused on identifying the correct legal holding from candidate options, strengthening precedent-level reasoning.
- **Expert 2 — LegalBench**: focused on broader legal instruction-following and heterogeneous legal NLP tasks, improving general legal competence.

After training, the project investigates whether these specialized skills can be fused through **adapter merging strategies** such as **TIES**, **DARE**, and **DARE + TIES**, with the goal of obtaining a single model that preserves the strengths of both experts.

## 🧠 Technical Focus

This repository is centered on the following technical themes:

- **Parameter-efficient fine-tuning** of a large language model with LoRA.
- **Domain adaptation for legal NLP**, using curated legal datasets.
- **Model merging**, where independently trained LoRA adapters are combined without retraining a full model from scratch.
- **Comparative evaluation**, including base model, task-specific experts, and merged variants.
- **Qualitative and quantitative analysis** to understand capability gains and interference effects.

The notebook is not just a training script: it is an end-to-end experimental pipeline for studying how legal expertise can be decomposed, trained separately, and recomposed.

## 🏗️ Core Architecture

### Base Model
The project uses **Llama 3.1 8B Instruct** as the foundation model. It provides a strong general-purpose language understanding backbone, which is then adapted to legal tasks without modifying all model weights.

### Fine-Tuning Strategy
Fine-tuning is performed through **LoRA adapters**, allowing the model to learn task-specific legal knowledge with significantly lower computational cost than full fine-tuning. The configuration is intentionally kept consistent across both experts so that their learned deltas can later be merged in a compatible way.

### Training Framework
The implementation relies on **Unsloth** and the Hugging Face ecosystem to optimize:
- memory usage,
- inference speed,
- reproducibility,
- and training practicality in constrained GPU environments.

This makes the project suitable for experimental academic workflows where efficiency matters as much as model quality.

## 📚 Datasets and Legal Specialization

### CaseHOLD
CaseHOLD is used to train a model specialized in identifying the correct **holding** from judicial decisions. This task helps the model learn:
- legal precedent interpretation,
- structured legal reasoning,
- and discriminative understanding of judicial context.

### LegalBench
LegalBench contributes a broader and more diverse legal skill set. Since it contains heterogeneous tasks, it is useful for teaching the model more general legal instruction behavior across multiple subdomains and reasoning formats.

Together, the two datasets create a complementary setup:
- one adapter learns **depth in case-law reasoning**,
- the other learns **breadth in legal language understanding**.

## 🔬 Adapter Merging

One of the most distinctive aspects of the project is the investigation of **adapter merging**.

Instead of selecting a single fine-tuned expert, the project reconstructs the LoRA parameter updates and combines them using advanced merging algorithms:

- **TIES**: reduces interference by trimming updates, electing signs, and merging compatible parameter directions.
- **DARE**: applies stochastic dropping and rescaling to parameter deltas to reduce noise and over-amplification.
- **DARE + TIES**: combines both approaches to balance sparsity control and conflict-aware merging.

The merged dense updates are then **re-factorized into LoRA form** using randomized SVD, making the resulting adapters reusable and efficient.

This is a technically important contribution because it explores how specialized legal capabilities can be consolidated **without expensive multi-task retraining**.

## 📈 Evaluation Philosophy

The project includes a rigorous comparison between:

- the **base model**,
- the **CaseHOLD expert adapter**,
- the **LegalBench expert adapter**,
- and multiple **merged adapters**.

Evaluation is performed with metrics appropriate to each task:

- **Accuracy** for CaseHOLD, where the task is naturally multiple-choice and correctness is unambiguous.
- **Strict Exact Match** and **Soft Exact Match** for LegalBench, which better reflect the variability of generative legal outputs.

A final hold-out test evaluation is used to compare the strongest merged models against the original experts.

## 🧪 Key Findings

The project shows that **task-specific fine-tuning is highly effective**: both legal experts outperform the base model on their respective tasks, confirming that LoRA-based domain adaptation works well for legal NLP.

At the same time, the notebook highlights an important research challenge: **merging specialized adapters is difficult**. Although merged models can inherit part of the legal knowledge from both experts, performance degradation and interference remain significant issues. This makes the project especially valuable as an experimental study in the trade-off between **specialization** and **unification**.

## 💡 Why This Project Matters

This repository is relevant for anyone interested in:

- legal AI and computational law,
- efficient LLM specialization,
- multi-expert model composition,
- adapter arithmetic and merging research,
- and practical experimentation with domain-specific LLMs.

It demonstrates a realistic legal AI workflow where performance, efficiency, and modularity are treated as first-class engineering goals. ⚙️

## 🛠️ Main Technologies

- **Python**
- **Jupyter Notebook**
- **PyTorch**
- **Hugging Face Transformers / Datasets**
- **Unsloth**
- **LoRA / PEFT**
- **safetensors**

## 📌 Repository Outcome

In summary, this project delivers a **modular legal LLM experimentation pipeline** that:
- fine-tunes legal expert adapters,
- evaluates them on distinct legal benchmarks,
- merges them through advanced delta-merging strategies,
- and studies the limits of building a unified legal reasoning assistant.

It is best understood as a **research and engineering prototype** for legal domain adaptation rather than a fully packaged production application.

## 👥 Creators

- **M. Fabiani**
- **T. Falaschi**
- **A. Franchini**
- **R.A. Sacco**
