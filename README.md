# Attention Is All You Need — Transformer Replication

A from-scratch PyTorch implementation of the Transformer architecture from the paper:

> **Attention Is All You Need**
> Vaswani et al., 2017
> https://arxiv.org/abs/1706.03762

Trained on the WMT14 English→German translation task.

---

## Repo Structure

```
attention_is_all_you_need/
├── config.py       # Hyperparameters (D_MODEL, N_HEADS, N_LAYERS, etc.)
├── vocab.py        # Tokenization, vocabulary building, and encoding
├── dataset.py      # TranslationDataset class + DataLoader setup
├── model.py        # Full Transformer architecture (classes)
├── train.py        # Training loop
├── translate.py    # Inference, BLEU evaluation
├── inference.py    # Ready-to-run inference script (loads checkpoint, translates)
├── requirements.txt
└── data/           # WMT14 EN-DE data (not committed — see below)
    ├── train.en / train.de
    └── val.en   / val.de
```

## File Responsibilities

| File | Responsibility |
|---|---|
| `config.py` | All hyperparameters in one place — `D_MODEL`, `N_HEADS`, `N_LAYERS`, `D_FF`, `DROPOUT`, `MAX_LEN`, `BATCH_SIZE` |
| `vocab.py` | `tokenize()`, `build_vocab()`, `encode()` — pure functions, no side effects |
| `dataset.py` | `TranslationDataset(Dataset)` class, `collate_fn` for padding, `get_dataloader()` |
| `model.py` | `PositionalEncoding`, `MultiHeadAttention`, `FeedForward`, `EncoderLayer`, `DecoderLayer`, `Encoder`, `Decoder`, `Transformer` |
| `train.py` | Training loop — loads data, builds model, runs epochs with Adam + cross-entropy loss. Saves `checkpoint.pt` on completion. |
| `translate.py` | `translate_sentence` (greedy decoding), `compute_bleu` (corpus BLEU), `evaluate_bleu` (val set evaluation) |
| `inference.py` | Load `checkpoint.pt` and translate a sentence — edit the `sentence` variable and run |

---

## Model Architecture

Matches the base model from the paper:

| Hyperparameter | Value |
|---|---|
| `D_MODEL` | 512 |
| `N_HEADS` | 8 |
| `N_LAYERS` | 6 (encoder + decoder) |
| `D_FF` | 2048 |
| `DROPOUT` | 0.1 |
| `MAX_LEN` | 100 |

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Place WMT14 data files in `data/` (or decompress from `.gz`):

```
data/train.en  data/train.de
data/val.en    data/val.de
```

## Training

```bash
python train.py
```

Saves `checkpoint.pt` on completion.

## Inference

Edit the `sentence` variable in `inference.py`, then run:

```bash
python inference.py
```

---

## Running on Google Colab

1. Go to [colab.research.google.com](https://colab.research.google.com) and create a new notebook.

2. Set the runtime to GPU: **Runtime → Change runtime type → T4 GPU**

3. Clone this repo (includes code + data):

```python
!git clone https://github.com/Aryan9403/attention_is_all_you_need.git
%cd attention_is_all_you_need
```

4. Install dependencies:

```python
!pip install -r requirements.txt -q
```

5. Run training:

```python
!python train.py
```

6. Download the checkpoint — Colab runtimes are temporary, so save `checkpoint.pt` before the session ends:

```python
from google.colab import files
files.download("checkpoint.pt")
```

Save it to your local project root if you want to run inference locally later.

7. Run inference in Colab — edit the `sentence` variable as needed in `inference.py`, then:

```python
!python inference.py
```

To run locally instead: place `checkpoint.pt` in the project root and run `python inference.py`.
