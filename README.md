<h1><img src="images/dirtflow.svg" width="48" height="48" alt="" align="absmiddle"> Cobbleflow</h1>

Cobbleflow is an independent fork of [Dirtflow](https://github.com/IvanBanny/dirtflow-v0), created by IvanBanny. It is not affiliated with or endorsed by the upstream project.

Upstream links: [Research](https://github.com/IvanBanny/dirtflow-v0) |
[Model](https://huggingface.co/IvanBanny/dirtflow-v0) |
[Engine](https://github.com/IvanBanny/dirtflow-v0-engine) |
[Mod](https://github.com/IvanBanny/dirtflow-v0-mod) |
[Demo](https://huggingface.co/spaces/IvanBanny/dirtflow-v0)

Dirtflow generates Minecraft builds from text and the surrounding blocks. It can build within existing terrain or edit part of a construction. This repository contains the (minimal) PyTorch implementation and training code for **Dirtflow: Adapting 3D Generative Models for Minecraft World Editing**.

You can try the model in the [browser demo](https://huggingface.co/spaces/IvanBanny/dirtflow-v0), or use the [mod](https://github.com/IvanBanny/dirtflow-v0-mod) and [engine](https://github.com/IvanBanny/dirtflow-v0-engine) to select and edit regions inside Minecraft.

![Selected generations, with their prompts and terrain inputs](images/examples.png)

Selected examples from the paper, with the engine's block-placement corrections. The first two rows were generated in empty space; the last row shows the input terrain beside each result.

## Model

Consider adding a house to a hillside. The model needs to see the slope and know where it is allowed to build. We give it the existing blocks and two masks: `observed` records which cells we have read from the world (including air), and `edit` marks the cells it can change. For a repair, it also sees the blocks left in the damaged wall. We put the selection and its surroundings on a 64 x 64 x 64 grid, one cell per Minecraft block.

We start from the two text-conditioned XL flow models in [TRELLIS 1.0](https://github.com/microsoft/TRELLIS). The first generates geometry; the second generates features at the occupied locations. We fine-tune both to read Minecraft worlds and replace TRELLIS's mesh, Gaussian and radiance-field decoders with a classifier over block states. Both Transformers keep their 28 blocks of width 1280 and cross-attention to frozen CLIP ViT-L/14 text features.

![Weight transfer and the two generation stages](images/architecture.png)

The structure stage works in the latent space of an occupancy VAE. We first fine-tune this VAE on Minecraft builds, then freeze it while training the flow. It compresses a binary 64 x 64 x 64 occupancy grid into an eight-channel 16 x 16 x 16 latent. A new convolutional encoder reads the observed block states and masks and produces 16 channels on that same latent grid. We concatenate these with the eight-channel noisy latent and the previous step's eight-channel estimate of the clean latent (self-conditioning). The Transformer takes these 32 channels and predicts an eight-channel velocity for the occupancy latent. We decode the sampled latent to occupancy and pass the occupied cells inside the selection to the material stage.

The material stage generates an eight-dimensional vector at each candidate location. It also reads nearby observed blocks and air. Sparse convolutions extract local features, and 2 x 2 x 2 pooling reduces the number of tokens passed to the Transformer. The output is upsampled back to the original coordinates through sparse convolution blocks with skip connections. World observations and self-conditioning expand this flow's input from 8 to 42 channels; its velocity output still has eight channels. For both flows, we copy the pretrained input weights and initialize the added columns to zero, then train the whole projection.

A new readout converts the material vectors to one of 29,669 legal Minecraft 1.21.11 block states, including properties such as a stair's orientation. It takes the sampled vector and the material network's final 256-dimensional features (before the velocity projection, from the last text-conditioned sampling step). We train the readout and block embeddings from scratch, together with the world encoder and added task and metadata embeddings. The coordinates are fixed; the readout can remove a block by predicting air.

Both stages use continuous flow matching. At inference, we start from Gaussian noise and integrate the predicted velocities with 30 Euler steps per stage and classifier-free text guidance of 5. After predicting the block states, we copy the original blocks outside the selection back into the result.

## Sampling

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The lockfile installs PyTorch with CUDA 13.2. GPU sampling requires BF16 support; `--device cpu` uses FP32.

```bash
git clone https://github.com/IvanBanny/dirtflow-v0.git
cd dirtflow-v0
uv venv --python 3.12 ~/.venvs/cobbleflow
UV_PROJECT_ENVIRONMENT=~/.venvs/cobbleflow uv sync --frozen --extra dev
source ~/.venvs/cobbleflow/bin/activate
python sample.py "a small stone cottage with a wooden roof" \
    --size 20 20 20 --seed 42 --output outputs/cottage.voxel
```

The first run downloads 9.3 GB of weights and model assets from Hugging Face into the same cache used by the engine. `python -m cobbleflow.download` downloads them separately and prints the directory to use with `--bundle`.

`--size` gives the selection's X, Y and Z dimensions, with Y pointing up. The selection is limited to 10,000 cells and 58 cells along any axis. The output contains the full 64 x 64 x 64 grid in the voxel-tensor-v1 format; [voxel.py](cobbleflow/voxel.py) has the reader and writer. This sampler stops after block-state prediction. The engine also applies placement rules, for example to handle gravity and the two halves of a door.

To edit an existing world, save an NPZ file with three arrays of shape `[64, 64, 64]`:

| Array | Contents |
| --- | --- |
| `before` | Existing block-state IDs, `int64` |
| `observed` | Boolean mask of cells read from the world, including air |
| `edit` | Boolean mask of cells to generate or replace |

IDs refer to `assets/input-registry.json` in the model directory. [Schema.normalize_input()](cobbleflow/schema.py) converts a block-state string to an ID. Every editable cell must be observed; set `before` to zero outside `observed`.

```bash
python sample.py "a stone wall" --input world.npz --task repair \
    --seed 42 --output outputs/wall.voxel
```

`repair` includes the surviving blocks in the material stage's candidate locations. Use `--task material_only` to change materials while keeping the existing occupied cells. For Python use, [Sampler.generate()](cobbleflow/sampling.py) accepts the same arrays and returns the block-state grid.

### Image conditioning

Bundles can optionally be conditioned on an image of the build as well as text. `upgrade.py` adds one linear projection per stage that maps the patch tokens of a frozen image encoder to the flows' 768-wide text-token space:

```bash
python upgrade.py --bundle "$bundle" --output /models/cobbleflow-image \
    --image-encoder facebook/dinov2-with-registers-large --image-size 224
```

The projections start at zero and must be trained (see below); the released weights have no image projections. Version 2 bundles record the encoder's name, revision, token width, input resolution and a hash of its weights; the encoder itself is not copied into the bundle. At 224 x 224 pixels, DINOv2 large with registers gives 261 tokens of width 1024 (518 pixels, as in TRELLIS, gives 1,374). The image tokens follow the text tokens in the cross-attention context, so the prompt can be empty:

```bash
python sample.py --image render.png --bundle /models/cobbleflow-image \
    --seed 42 --output outputs/from-image.voxel
```

`--image-encoder` loads the recorded encoder from another local path or hub id; its weights must match the recorded hash. Classifier-free guidance compares the conditioned branch (text and image) with null text, using the same scale. The engine and mod do not send images yet.

## Training

We train the stages separately, using a velocity prediction loss for each ([objectives.py](cobbleflow/objectives.py)). Text is replaced by the empty prompt for 10% of examples. Examples with an image instead use one random view and are trained without conditioning (10%), with text only (20%), with the image and empty prompt (35%) or with both (35%); these shares are `MODALITY_DROPOUT` in objectives.py. The image projections train at the new-parameter learning rate. Material training also includes cross-entropy over block states and a term to discourage the learned embeddings from collapsing. Its coordinates come from the occupied cells of the training build. We sometimes add patches of air so it learns to remove excess candidates, but we don't train it on incomplete generated structures.

The training corpus is not redistributed. To train on your own builds, prepare voxel-tensor-v1 files and a JSONL list of their paths and captions. Paths are relative to the list; at least two builds are needed for replacement tasks.

```json
{"path":"builds/cottage.voxel","captions":["a small stone cottage with an oak roof"]}
{"path":"builds/tower.voxel","captions":["a square stone tower"]}
```

Optional `images` lists rendered views of the build, relative to the list; they are encoded only with `--image-encoder` and an upgraded bundle:

```json
{"path":"builds/cottage.voxel","captions":["a small stone cottage"],"images":["renders/cottage-0.png","renders/cottage-1.png"]}
```

Each build can have one to five captions. With five captions, we assign a style embedding to each in this order: factual, evocative, tags, structured attributes, second person. Optional `weight` controls how often a build is sampled within its domain; `score` supplies a quality score from 0 to 10 (omit it to use the unknown-score condition). Set `fragment` to `true` for a piece cut from a larger build: it is trained only on completion, replacement, repair and material assignment, never as a whole object generated from scratch. Keep such rows in domain 0.

```bash
bundle=$(python -m cobbleflow.download)
python prepare.py --sources /data/sources.jsonl --bundle "$bundle" \
    --output /data/prepared
```

This converts block states to registry IDs and caches CLIP text features. With `--image-encoder` (a local path or hub id for the bundle's encoder), it also caches the image tokens of every view in float16, about 0.5 MB per view at 224 pixels. During training, [tasks.py](cobbleflow/tasks.py) constructs edits from these complete builds: generation in empty space or on a flat ground plane, completion, replacement, repair, and material assignment on fixed geometry. You can also construct training pairs yourself; [data.py](cobbleflow/data.py) defines the NPZ fields and index format.

The configs in [configs/](configs/) use a global batch of six and 8-bit AdamW. Structure training runs for 2.04 million examples and material training for 2.40 million, counting repeated builds and crops. Peak learning rates are 3e-5 for pretrained parameters and 3e-4 for new parameters.

By default, the structure config mixes Minecraft builds with mesh examples, reducing the mesh share from 30% to 5% over training. For Minecraft-only data, use `configs/structure_minecraft.py`, which turns the mesh share off. To include meshes, voxelize them first and set `domain` in their source rows to 1 for shells or 2 for filled meshes; Minecraft rows use 0, the default. Material training uses only Minecraft rows.

```bash
UV_PROJECT_ENVIRONMENT=~/.venvs/cobbleflow uv sync --frozen --extra train --extra dev
torchrun --standalone --nproc-per-node=6 train.py \
    --config configs/structure.py --bundle "$bundle" \
    --data /data/prepared/index.jsonl --output /runs/structure
torchrun --standalone --nproc-per-node=6 train.py \
    --config configs/materials.py --bundle "$bundle" \
    --data /data/prepared/index.jsonl --output /runs/materials
```

To train only the conditioning path (image projection, cross-attention and its norm) and keep every other released weight, use `configs/structure_conditioning.py` and `configs/materials_conditioning.py`, or set `trainable="conditioning"` in a config.

These commands continue training the released weights with a fresh optimizer. You can use one, two or three GPUs by changing `--nproc-per-node`; gradient accumulation keeps the global batch at six. `--max-updates 2` runs a short check. To resume an interrupted run, add `--resume /runs/structure/checkpoint.pt` (or the material checkpoint). TensorBoard logs are written to the run directory.

[notebooks/colab_smoke.ipynb](notebooks/colab_smoke.ipynb) runs this short check on a Google Colab GPU, with images, and reports peak GPU memory; [notebooks/make_sample.py](notebooks/make_sample.py) packs the sample of source rows it needs.

To measure a bundle on held-out builds, generate each one from scratch and compare it with the build itself:

```bash
python evaluate.py --sources /data/sources-eval.jsonl --bundle "$bundle" \
    --output /runs/eval
```

Each row is generated from its first caption (`text`), its first image view (`image`) or both; a bundle without image conditioning scores `text` only. `summary.json` reports, per mode, the occupancy IoU, the share of cells occupied in both grids that have the same block (`block`) or the same block state (`state`), and the share of all edited cells that match exactly. Builds beyond the edit limits are resized to fit, as in training. [notebooks/colab_evaluate.ipynb](notebooks/colab_evaluate.ipynb) runs this on Colab.

To initialize the flows from TRELLIS instead, download the two checkpoints from its [Text XL release](https://huggingface.co/microsoft/TRELLIS-text-xlarge/tree/e0b00432b8e3a8ecee0df806ab1df9f7281f2be4/ckpts):

```bash
python initialize.py --bundle "$bundle" \
    --structure-flow /models/trellis/ss_flow_txt_dit_XL_16l8_fp16.safetensors \
    --material-flow /models/trellis/slat_flow_txt_dit_XL_64l8p2_fp16.safetensors \
    --output /models/cobbleflow-initial --seed 0
```

Then use `--bundle /models/cobbleflow-initial` in the training commands. The occupancy VAE is already adapted to Minecraft and remains frozen; this command initializes the two flows and their new inputs and readout.

To use the trained model with the engine, export the checkpoints:

```bash
python export.py --bundle "$bundle" \
    --structure /runs/structure/checkpoint.pt \
    --materials /runs/materials/checkpoint.pt --output /models/my-cobbleflow
```

Export selects the exponential moving average (EMA) weights for structure and the directly optimized weights for materials. Load the result with `dirtflow-engine --model /models/my-cobbleflow`.

## Development

The model definitions are in [cobbleflow/model/](cobbleflow/model/). [sampling.py](cobbleflow/sampling.py) contains the generation loops, and [training.py](cobbleflow/training.py) contains optimization and checkpoint resume.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' pytest -m 'not integration'
ruff check --no-cache cobbleflow tests configs *.py
ruff format --check --no-cache cobbleflow tests configs *.py
mypy --cache-dir /tmp/cobbleflow-mypy cobbleflow
python -m build
```

To run the [CUDA training and generation tests](tests/test_integration.py) with the released weights:

```bash
DIRTFLOW_TEST_BUNDLE="$(python -m cobbleflow.download)" \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 pytest -m integration
```

Set `DIRTFLOW_ENGINE_SRC` to the engine checkout's `src/` directory to also compare generated grids between the two implementations. Set `DIRTFLOW_TRELLIS` to a directory containing the two TRELLIS checkpoints to test `initialize.py`.

## License

Code and released weights are licensed under Apache 2.0; see [LICENSE](LICENSE) and the [model license](https://huggingface.co/IvanBanny/dirtflow-v0/blob/main/LICENSE). Third-party code notices are in [LICENSES/](LICENSES/). Training-data and Minecraft asset rights remain with their respective owners.
