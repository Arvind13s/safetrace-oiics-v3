
# SafeTrace — OIICS v3.0 Incident Classification

**A domain-specific AI model for classifying OSHA severe-injury incident narratives using Qwen3.5-4B and LoRA fine-tuning.**

<p align="center">
  <a href="https://huggingface.co/Arvind13s/safetrace-oiics-v3-qwen3.5-4b-lora">Hugging Face Model</a> •
  <a href="https://www.kaggle.com/models/arvindsingh13/adaption_safe-74897ab9-1add-41b0-a3bf-35529ddaab50">Kaggle Model</a>
</p>

## Overview

SafeTrace is an AI-powered workplace injury classification project designed to transform unstructured OSHA severe-injury incident narratives into structured OIICS classification codes.

The model predicts five classification categories:

1. Event
2. Nature
3. Part of Body
4. Source
5. Secondary Source

The objective is to support consistent incident classification, workplace safety analytics, and downstream integration into safety intelligence systems.

## Built With

- Qwen3.5-4B
- Supervised Instruction Fine-Tuning
- Parameter-Efficient Fine-Tuning (PEFT)
- LoRA
- Python
- PyTorch
- Hugging Face Transformers
- Adaption Adaptive Data
- Adaption AutoScientist
- Adaption Visualize

## Adaption Workflow

SafeTrace was developed using the Adaption platform's model development workflow.

### 1. Adaptive Data

Prepared the OSHA severe-injury incident dataset and applied a Blueprint to guide structured classification output and label preservation.

### 2. AutoScientist

Trained a custom Qwen3.5-4B model using supervised instruction tuning and LoRA.

Training configuration:

| Parameter | Value |
|---|---|
| Base model | Qwen3.5-4B |
| Training method | Instruction Fine-Tuning |
| Adapter | LoRA |
| Rank | 32 |
| Alpha | 64 |
| Learning rate | 1e-5 |
| Configured epochs | 3 |
| Training records | 6,898 |

Original prompt and completion columns were used as training targets.

### 3. Visualize

Explored workplace incident patterns and classification insights through Adaption Visualize.

### 4. Model Release

The trained LoRA adapter has been published publicly.

- [Hugging Face](https://huggingface.co/Arvind13s/safetrace-oiics-v3-qwen3.5-4b-lora)
- [Kaggle](https://www.kaggle.com/models/arvindsingh13/adaption_safe-74897ab9-1add-41b0-a3bf-35529ddaab50)

## Dataset and Evaluation Design

The project uses OSHA severe-injury incident records.

The primary chronological experiment uses:

| Split | Period | Records |
|---|---|---:|
| Training | Jan–Sep 2024 | 6,898 |
| Development | Oct–Dec 2024 | 2,133 |
| Held-out test | Jan–Dec 2025 | 9,543 |

The 2025 records are held out from model training.

The project evaluates:

- Accuracy
- Macro-F1
- Precision and recall
- Five-field exact-match accuracy
- Structured JSON validity
- Per-class performance

Independent baseline-versus-adapted evaluation is being conducted. Final performance figures will be documented with the evaluation protocol and test scope.

## Repository Structure

```text
safetrace-oiics-v3/
│
├── docs/
│   ├── ADAPTION_WORKFLOW.md
│   ├── DATA_CARD.md
│   ├── EXPERIMENT_PLAN.md
│   └── PROJECT_SPEC.md
│
├── model_card/
│   └── MODEL_CARD_TEMPLATE.md
│
├── scripts/
│   ├── diagnose_dataset.py
│   ├── evaluate_safetrace.py
│   ├── extract_checkpoint.py
│   ├── inspect_code_columns.py
│   ├── launch_adaption_training.py
│   ├── predict_safetrace.py
│   ├── prepare_oiics_dataset.py
│   └── publish_model.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── README.md
├── CHANGELOG.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

Dataset files and trained model weights are hosted separately and are not included in this Git repository.

## Getting Started

Clone the repository:

```bash
git clone https://github.com/Arvind13s/safetrace-oiics-v3.git
cd safetrace-oiics-v3
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

GPU-enabled PyTorch installation may require a platform-specific installation command.

## Intended Use

SafeTrace is intended for research, workplace incident classification, and decision-support experiments involving occupational injury narratives.

Predictions must be reviewed by qualified personnel. The model is not intended to replace safety professionals or independently determine legal, regulatory, insurance, employment, or compliance outcomes.

## Limitations

- Predictions may contain incorrect or incomplete classifications.
- OIICS taxonomy version differences must be considered.
- Independent evaluation results and their scope must be considered before deployment.
- The repository contains the project implementation, not the complete base model or LoRA weights.

## Author

**Arvind Singh**

- GitHub: [Arvind13s](https://github.com/Arvind13s)
- Hugging Face: [Arvind13s](https://huggingface.co/Arvind13s)

## Acknowledgements

Developed as part of the **Adaption Adaptive Intelligence Challenge**, using Adaption's Adaptive Data, AutoScientist, and Visualize workflow.

Base model: Qwen3.5-4B.
