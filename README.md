# Mini-GPT From Scratch (PyTorch)

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c?logo=pytorch&logoColor=white)
![Hardware](https://img.shields.io/badge/GPU-RTX%205070-76b900?logo=nvidia&logoColor=white)

A character-level decoder-only **GPT (Transformer)** implemented from scratch in PyTorch without high-level Hugging Face wrappers, trained locally on an NVIDIA RTX 5070.

## Architecture
Built manually with `torch.nn`:
- Token & learned positional embeddings
- **Multi-Head Causal Self-Attention** (`Q, K, V` projections + lower-triangular `tril` mask)
- Pre-norm Transformer blocks (`LayerNorm` + residual skip connections)
- Position-wise Feed-Forward network with `ReLU` & `Dropout`
- Cross-entropy loss and `AdamW` optimizer

## Configuration & Results

| Parameter | Value |
| :--- | :--- |
| **Dataset** | `[tinyshakespeare / input.txt]` |
| **Context length (`block_size`)** | `[256]` |
| **Embedding dim (`n_embd`)** | `[384]` |
| **Layers / Heads (`n_layer` / `n_head`)** | `[6 / 6]` |
| **Parameters** | `[~10.79M]` |
| **Final Train / Val Loss** | **`[1.2394]` / `[1.5096]`** |

## Sample Output
CORIOLANUS:
Faith?

CORIOLANUS:
I confushio: saintute, I am
Not sleep that becange to be here scarried.
Mercutious woe and for to rediness not affly
By the gremation; if you we hear from you
beseech you, with mouth virth her. They 'remember'd of name?

COLUSER:
Then, Mercutio, Mastius, God lord!'

LADY CAPULET:
Should he is this thou be decour
As knee his snort-wherefore so lent, and to success'd
The death? Caallan's profam: a horse amorror
talk, I enswer loyd, say, by his part years:
Woe, lady, to soul talk the part of the faid,
And I shall she Angue leters, forth the strength.

First Will Hurtester Rome; ence sheister will
Me to be it to stands.

To-morrow mistake.

HENRY VINCENTIO:
I thouguean of this arms, fats the virtuous to ne'er
For rights, thou art very Wallow,
You are not eter and your friendsuire dotal.

VIRGILO:
Is it is draw well.

ISABELLA:
What sit was your hurse;
Undraded yet thank you would you wert
Becute that hear Christing induct:
All did is brow but we s

# Quick Start
```python
git clone https://github.com/youngstartuper/mini-gpt-from-scratch.git
cd mini-gpt-from-scratch
pip install torch
python gpt.py
```

# Acknowledgments
Architecture inspired by Andrej Karpathy's Neural Networks: Zero to Hero (Let's build GPT: from scratch) and the Attention Is All You Need paper.
