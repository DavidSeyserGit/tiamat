# Baby Dragon Hatchling (BDH) – Trainable PyTorch Port

A clean, trainable PyTorch implementation of the textual BDH architecture from
_Kosowski et al., "The Dragon Hatchling: The Missing Link between the
Transformer and Models of the Brain" (arXiv:2509.26507)_ and the official
reference repo [pathwaycom/bdh](https://github.com/pathwaycom/bdh).

This is **not** the official implementation; it is a compact, hackable version
focused on the core ideas:

* **Byte-level vocabulary** (256 symbols). No tokenizer.
* **Recurrent weight sharing** – one encoder / encoder_v / decoder reused at
  every layer pass.
* **Symmetric Q=K attention** with causal `diagonal=-1` mask and no softmax.
* **Sparse positive activations** via ReLU + optional top-k hard filter.
* **Fast-weight synaptic memory σ** replacing the vector-based KV-cache.
  During generation the model carries a compact `(D, N)` Hebbian state matrix
  forward instead of caching every past key/value.

## Files

| File | Purpose |
|------|---------|
| `bdh.py` | The `BDH` model and `BDHConfig`. |
| `config.py` | `TrainConfig` dataclass with YAML/JSON save/load and CLI helpers. |
| `config.yml` | Default training hyperparameters. |
| `data.py` | `ByteDataset` / `ByteDataModule`: PyTorch loaders over `data.bin`. |
| `prepare.py` | Download a corpus and convert it to `data.bin`. |
| `train.py` | Full training loop with checkpointing, mixed precision, sampling. |
| `generate.py` | Load a checkpoint and generate text from a prompt. |
| `requirements.txt` | Python dependencies. |

## Quick start

### 1. Prepare data

Download tiny-shakespeare and convert it to a byte-level `data.bin`:

```bash
python prepare.py
```

Or use your own text file:

```bash
python prepare.py --input my_corpus.txt --output data.bin
```

Or load a dataset from Hugging Face:

```bash
python prepare.py --hf_dataset open-web-math/open-web-math \
    --hf_split train --hf_column text --output data.bin
```

For huge datasets, stream them instead of loading into memory:

```bash
python prepare.py --hf_dataset monology/pile-uncopyrighted \
    --hf_split train --hf_column text --streaming --output data.bin
```

### 2. Train

```bash
python train.py
```

This reads `config.yml` by default. Edit the YAML to change hyperparameters, or
override on the command line:

```bash
python train.py --n_layer 8 --batch_size 64 --max_iters 5000
```

Resume a run:

```bash
python train.py --resume out/ckpt.pt
```

Multi-GPU DDP:

```bash
torchrun --standalone --nproc_per_node=2 train.py
```

Checkpoints are saved to `out/ckpt.pt` and `out/config.yml` whenever validation
loss improves.

### 3. Generate

```bash
python generate.py --checkpoint out/ckpt.pt --prompt "To be or " \
    --max_new_tokens 200 --temperature 0.8 --top_k 5
```

## Example `config.yml`

```yaml
# Data
data_path: data.bin
out_dir: out
val_ratio: 0.1

# Model
n_layer: 6
n_embd: 256
n_head: 4
mlp_mult: 128
dropout: 0.1
target_sparsity: 0.05
hebbian_lr: 1.0
gradient_checkpointing: false

# Training
block_size: 512
batch_size: 32
gradient_accumulation_steps: 1
max_iters: 3000
warmup_iters: 200
lr: 0.001
min_lr: 0.0001
weight_decay: 0.1
grad_clip: 1.0
beta1: 0.9
beta2: 0.95

# System
device: null
dtype: bfloat16
compile: false
seed: 1337
num_workers: 4

# Logging
eval_interval: 100
eval_iters: 50
log_interval: 10
sample_interval: 200
sample_length: 100
```

## Key hyperparameters

| Field | Description |
|-------|-------------|
| `n_layer` | Recurrent depth (how many times the shared weights are reused). |
| `n_embd` | Token embedding dimension `D`. |
| `n_head` | Number of attention heads. |
| `mlp_mult` | Sets per-head latent width `N = mlp_mult * D / n_head`. |
| `target_sparsity` | Desired active-neuron density after the ReLU top-k filter. |
| `hebbian_lr` | η in the Hebbian update `Δσ = η · outer(v, k)`. |
| `block_size` | Training sequence length. |
| `batch_size` | Per-device batch size. |

## VRAM estimates

BDH's per-head latent width `N = mlp_mult * D / n_head` is large by default,
so activations dominate memory. Use `gradient_checkpointing: true` to cut
activation memory by roughly `n_layer` (at the cost of ~20-30% slower steps).

| Config | Params | Batch / Seq | dtype | GC | Est. VRAM |
|--------|--------|-------------|-------|----|-----------|
| Default (D=256, mlp=128, L=6, B=32, T=512) | ~25 M | 32 / 512 | bf16 | off | ~20 GB |
| Default (same) | ~25 M | 32 / 512 | bf16 | **on** | **~4 GB** |
| Medium (D=256, mlp=32, L=6, B=16, T=256) | ~6.5 M | 16 / 256 | bf16 | on | ~1 GB |
| Small (D=128, mlp=16, L=4, B=8, T=128) | ~1.6 M | 8 / 128 | bf16 | on | ~200 MB |

If VRAM is tight, lower `mlp_mult`, `block_size`, or `batch_size` first.

## Differences from the official repository

* The official repo uses `torch.compile` by default and trains on the full
tiny-shakespeare corpus; this port keeps compilation optional for broader
hardware support.
* The Hebbian synaptic state `σ` is materialized and cached during generation;
the official open-source repo computes attention directly without an explicit
state matrix.
* Position encoding is RoPE in the batched training path and RoPE with absolute
positions in the stateful generation path, so the persistent `σ` remains valid.

## License

Model code is provided for research and educational use. See the original paper
and [pathwaycom/bdh](https://github.com/pathwaycom/bdh) for the official
implementation and licensing terms.
