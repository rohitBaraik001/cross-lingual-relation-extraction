# Cross-Lingual Relation Extraction

Three approaches to extracting semantic relation labels from a sentence and an identified entity pair across English, Hindi, Kannada, Odia (Oriya), and Tulu. Developed by Rohit Baraik for COL772 coursework at IIT Delhi.

## Problem

Given a sentence and two entity mentions, predict a relation from the assignment ontology or `NA` when applicable. The entity mentions are supplied; this is relation classification, not named entity recognition or joint entity discovery. Training normalizes labels to an English ontology where applicable; inference maps predictions to target-language labels for Hindi and Kannada.

## System architecture

```mermaid
flowchart TD
    A[Sentence and entity pair] --> B[Q1: Entity-span classification]
    A --> C[Q2: Autoregressive label generation]
    A --> D[Q3: Few-shot in-context learning]
    B --> E[Marked sentence plus Qwen 1.5B with LoRA]
    E --> F[Mean pool each entity span and concatenate]
    F --> G[Linear classifier and argmax]
    C --> H[Instruction prompt plus Qwen 1.5B with LoRA]
    H --> I[Generate label tokens and match ontology]
    D --> J[TF-IDF plus FAISS top-8 examples]
    J --> K[Llama 3.1 8B Instruct chat prompt]
    K --> L[Generate and match relation label]
    G --> M[Language-specific label mapping]
    I --> M
    L --> M
    M --> N[Predictions in original JSONL schema]
```

### Q1 — Entity-span classification

Entity mentions are surrounded by `[E1] ... [/E1]` and `[E2] ... [/E2]`. Qwen2.5-1.5B produces final hidden states. For each entity, the implementation averages the hidden vectors between its markers and concatenates the two resulting vectors. A linear layer maps the combined `2 × hidden_size` vector to the number of relation classes. Inverse-frequency weighted cross-entropy addresses class imbalance. LoRA adapters and the classifier are optimized while the base model is frozen. Missing/truncated markers trigger a fallback representation; this can be improved.

### Q2 — Autoregressive relation generation

A sentence/entity instruction prompt is followed by the English relation label and EOS. During training, prompt and padding tokens are masked (`-100`) so that loss is applied to the label and EOS only. Hindi and Kannada examples are upsampled 5×; available Odia and Tulu examples are upsampled 8×. Inference uses greedy decoding and extracts only generated tokens, then matches the ontology by exact match, case-insensitive match, longest substring, or `NA`.

### Q3 — Retrieval-augmented in-context learning

```mermaid
flowchart LR
    A[Labelled demonstration pool] --> B[TF-IDF vectors]
    Q[Test sentence] --> B
    B --> C[FAISS normalized inner product]
    C --> D[Select up to 8 demonstrations]
    D --> E[Chat prompt with ontology and entity pair]
    E --> F[Llama 3.1 8B Instruct]
    F --> G[Relation label]
```

The demonstration pool combines available target-language examples with a stratified English subset (up to 10 per relation). TF-IDF vectors are L2-normalized, so FAISS inner product gives cosine similarity. Retrieval falls back to stratified random sampling when the retrieval implementation fails. The model uses vLLM when importable, otherwise Hugging Face Transformers; there are no parameter updates in Q3. The current implementation rebuilds the TF-IDF index for each test sentence, rather than caching it.

## Configurations from the code

| Setting | Q1 | Q2 | Q3 |
| --- | --- | --- | --- |
| Model | Qwen2.5-1.5B | Qwen2.5-1.5B | Llama-3.1-8B-Instruct |
| Adaptation | LoRA + classifier | LoRA SFT | Few-shot prompting |
| LoRA rank / alpha | 16 / 32 | 16 / 32 | — |
| Target modules | Attention projections | Attention + MLP projections | — |
| Epochs | 2 | 2 | — |
| Effective batch | 32 | 16 | — |
| Learning rate | 2e-4 | 3e-4 | — |
| Training max length | 256 | 512 | — |
| Demonstrations | — | — | Up to 8 |

Both trained approaches use AdamW and a linear schedule with approximately 10% warmup. Q1 and Q2 load English and available Indic labelled data; Hindi and Kannada are normalized through inverse label maps. The source code optionally uses `tcy_val.jsonl` as training/demonstration data if appropriate files are missing, so split separation requires auditing before evaluating on Tulu.

## Repository layout

```text
cross-lingual-relation-extraction/
├── Q1/                     # classification train and inference scripts
├── Q2/                     # generative SFT train and inference scripts
├── Q3/                     # few-shot inference and retrieval
├── dataset.py              # entity marking and prompt formatting
├── utils.py                # JSONL reading and writing
├── requirements.txt        # suggested dependencies (not a tested lockfile)
└── README.md
```

## Setup and usage

Linux/WSL and a compatible GPU are recommended. Model weights are downloaded separately from the respective model hubs; Llama access may require accepting model terms. The Q3 model path is configurable through `Q3_MODEL`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Optional: install vLLM compatible with your CUDA/PyTorch environment.
```

The original course datasets and mappings are not included in the archive. Restore them locally, subject to the course/data terms, with at least this expected layout:

```text
en_sft_dataset/train.jsonl
sft_dataset/hi_train.jsonl
sft_dataset/kn_train.jsonl
sft_dataset/hi_map.json
sft_dataset/kn_map.json
sft_dataset/or_train.jsonl       # optional
sft_dataset/tcy_train.jsonl      # optional
```

Each record contains `sentText` and `relationMentions`, with `em1Text`, `em2Text` and a training `label` in each mention. Inference takes a separate test file in the same record structure. Example commands from repository root (replace the test file with a real held-out file):

```bash
python Q1/train.py outputs/q1
python Q1/infer.py hi /path/to/heldout_hi.jsonl outputs/q1

python Q2/train.py outputs/q2
python Q2/infer.py hi /path/to/heldout_hi.jsonl outputs/q2

python Q3/infer.py hi /path/to/heldout_hi.jsonl outputs/q3
```

Output filenames are `Q1_hi.jsonl`, `Q2_hi.jsonl`, and `Q3_hi.jsonl` in their corresponding output directories. The provided shell wrappers can also be run from their individual Q1/Q2/Q3 directories.

## Evaluation status and limitations

No prediction artifacts, metric files, or datasets were supplied with this project archive. No numerical F1, accuracy or relative performance claim is made. To compare the approaches fairly, use the same independent test set and ontology, verify that train and demonstration pools exclude evaluation records, and report micro-F1, macro-F1 and language-wise results using the assignment's scoring convention (including its treatment of `NA`). Audit the `tcy_val.jsonl` fallback and entity-marker truncation. The dependency list is a suggested setup, not a verified environment; full GPU execution has not been reproduced.

## Acknowledgements

COL772 coursework at IIT Delhi. The original submission acknowledged Claude for debugging assistance and no student consultation; documentation was subsequently prepared with AI assistance. Third-party models and course materials retain their respective terms. No redistribution license is asserted for course-provided code or data.
