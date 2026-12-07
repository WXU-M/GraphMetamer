# Graph Metamers

This project trains graph neural networks and generates **graph metamers** whose
internal model representations remain close to those of the original graph.
The generator can modify either node features or graph structure, making it
possible to study model sensitivity and over-invariance.

## Project Structure

```text
graph-metamers/
├── main.py           # CLI entry point and experiment orchestration
├── experiment.py     # dataset loading, model construction, and base training
├── generators.py     # adjacency/feature generators and metamer optimization
├── evaluation.py     # metrics, summaries, and visualizations
├── models.py         # GNN model definitions
├── requirements.txt  # Python dependencies
├── data/             # datasets downloaded or processed by PyG
└── checkpoints/      # new checkpoints, tensors, and heatmaps
```

## Supported Datasets and Models

Supported datasets:

- Cora
- CiteSeer
- PubMed
- Squirrel
- Chameleon

Supported models:

- GCN
- ChebNet
- GIN
- GAT
- GraphSAGE
- Graphormer
- GraphGAN
- M2MGNN

If a selected dataset is not already available under `data/`, PyTorch Geometric
will attempt to download it on the first run. PubMed is already included in this
repository; the other datasets require network access or manual preparation.

## Installation

Use an isolated Python environment. The pipeline has been runtime-tested with
Python 3.9.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The correct PyTorch CPU/CUDA build depends on the machine. If the default
PyTorch package in `requirements.txt` is unsuitable, install the appropriate
build from the [official PyTorch instructions](https://pytorch.org/get-started/locally/)
before installing the remaining dependencies.

> **NumPy compatibility:** GraKeL 0.1.10 may fail to import with NumPy 2.x.
> `requirements.txt` therefore pins NumPy to 1.26.3.

## Generation Modes

`--gen_mode` determines which part of the graph is optimized:

| Mode | Optimized input | Fixed input | Typical use |
|---|---|---|---|
| `feat` | Node features | Original graph structure | Study invariance to feature changes; lowest memory use |
| `adj` | Graph adjacency | Original node features | Study invariance to edge changes |

When feature generation is enabled, `--feat_gen_type` controls the generated
feature representation:

| Type | Description | Suggested use |
|---|---|---|
| `dis` | Generates binary features using an STE and learnable density | Sparse multi-hot features such as Cora and CiteSeer |
| `con` | Generates continuous non-negative features through ReLU | PubMed or experiments requiring continuous features |

### Memory Limitation

The current `adj` implementation explicitly maintains upper-triangular edge
parameters and constructs a dense `N × N` adjacency matrix. Its memory
complexity is approximately `O(N²)`.

Using `adj` directly on PubMed is not recommended. PubMed contains roughly
19,700 nodes, which results in approximately 194 million candidate edges in the
upper triangle alone and can easily exhaust system or GPU memory.

Recommended configurations:

- Prefer `--gen_mode feat` for PubMed.
- Cora and CiteSeer are more suitable for either `feat` or `adj` experiments.
- For a first run, reduce the epoch and run counts to verify the environment and
  available memory.

## Usage Examples

Run commands from the `graph-metamers/` directory.

### Example 1: Generate Node Features on PubMed

Keep the original PubMed graph structure and generate continuous node features
with a GCN:

```powershell
python main.py --dataset_name PubMed --model_type GCN --gen_mode feat --feat_gen_type con --target_layer 1 --num_runs 5
```

To generate binary features instead:

```powershell
python main.py --dataset_name PubMed --model_type GCN --gen_mode feat --feat_gen_type dis --target_layer 1 --num_runs 5
```

### Example 2: Generate Graph Structure on CiteSeer

Keep node features fixed and optimize only the graph edges:

```powershell
python main.py --dataset_name CiteSeer --model_type ChebNet --gen_mode adj --target_layer 1 --num_runs 5
```

The `adj` mode does not use a feature generator, so `--feat_gen_type` has no
effect in this experiment.

### Example 3: Run M2MGNN

```powershell
python main.py --dataset_name Cora --model_type M2MGNN --gen_mode feat --feat_gen_type dis --m2m_num_chunks 2 --m2m_lam 1.0 --num_runs 5
```

### Example 4: Quick Smoke Test

The following command uses one training epoch and one generator epoch. It is
intended only to verify the environment, data loading, and end-to-end execution;
it does not produce meaningful experimental results.

```powershell
python main.py --dataset_name PubMed --model_type GCN --gen_mode feat --feat_gen_type con --hidden_channels 4 --num_runs 1 --num_epochs_model 1 --num_epochs_gen 1 --patience1 1 --patience2 1
```

## Command-Line Arguments

| Argument | Default | Description |
|---|---:|---|
| `--dataset_name` | `CiteSeer` | Dataset name |
| `--model_type` | `ChebNet` | Base graph model |
| `--seed` | `42` | Initial random seed; run `i` uses `seed + i` |
| `--num_runs` | `5` | Number of independent experiment runs |
| `--target_layer` / `--key` | `1` | Model layer to match; either `1` or `2` |
| `--gen_mode` | `feat` | Generation mode: `feat` or `adj` |
| `--feat_gen_type` | `dis` | `dis` for binary features or `con` for continuous features |
| `--hidden_channels` | `32` | Number of hidden GNN channels |
| `--lr_model` | `0.001` | Base-model learning rate |
| `--wd_model` | `5e-4` | Base-model weight decay |
| `--lr_gen` | `5e-4` | Metamer-generator learning rate |
| `--num_epochs_model` | `10000` | Maximum base-model training epochs |
| `--num_epochs_gen` | `10000` | Maximum generator training epochs |
| `--patience1` | `5000` | Generator early-stopping patience |
| `--patience2` | `100` | Base-model early-stopping patience, monitoring validation loss |
| `--m2m_num_chunks` | `2` | Number of M2MGNN chunks |
| `--m2m_lam` | `1.0` | Weight of the M2MGNN regularizer |
| `--threshold` | `0.5` | Retained for CLI compatibility; top-k generators infer their own threshold |

Show the complete CLI help with:

```powershell
python main.py --help
```

## Experiment Pipeline

Each run performs the following steps:

1. Load the graph data and train/validation/test masks.
2. Train the base GNN and save the checkpoint with the best validation loss.
3. Freeze the base model and compute the original graph representation at the
   selected target layer.
4. Optimize either node features or graph structure so that the generated graph
   matches the original target-layer representation.
5. Restore the best generator state and discretize the generated result when
   required.
6. Compute prediction, feature, and structure metrics and save tensors and
   heatmaps.
7. Report the mean and standard deviation across all runs.

## Evaluation Metrics

Depending on the selected generation mode, the program reports some or all of
the following metrics:

- Relative target-layer representation loss.
- Feature cosine similarity and RBF similarity.
- Original and generated graph edge densities.
- Cosine similarity between upper-triangular adjacency vectors.
- Weisfeiler-Lehman structural similarity and degree-label WL similarity.
- Prediction-label agreement on all nodes and test nodes.
- Prediction-distribution similarity (`JS_SIM`) based on Jensen-Shannon
  divergence.
- Top-1 class-probability margin.
- A score combining feature/structure similarity with `JS_SIM`.

## Output Files

Outputs are written to:

```text
checkpoints/<dataset_name>/<model_type>/
```

Every filename contains the dataset, model, hidden dimension, feature-generator
type, and run index. For example:

```text
ds=PubMed_model=GCN_h=32_featgen=con_run=0_base.pth
ds=PubMed_model=GCN_h=32_featgen=con_run=0_xgen.pt
ds=PubMed_model=GCN_h=32_featgen=con_run=0_original_features.pt
ds=PubMed_model=GCN_h=32_featgen=con_run=0_metamer_features.pt
ds=PubMed_model=GCN_h=32_featgen=con_run=0_data_x_heatmap.png
ds=PubMed_model=GCN_h=32_featgen=con_run=0_x_gen_heatmap.png
ds=PubMed_model=GCN_h=32_featgen=con_run=0_difference_heatmap.png
```

- `*_base.pth`: base-model parameters with the best validation loss.
- `*_xgen.pt`: generated features used during evaluation.
- `*_original_features.pt`: original node features stored as a CPU tensor.
- `*_metamer_features.pt`: metamer node features stored as a CPU tensor.
- `*_heatmap.png`: heatmaps of the first `100 × 100` entries of the original
  features, generated features, and their difference.

In pure `adj` mode, the saved metamer feature tensor is identical to the
original feature tensor because only the graph structure is modified.
