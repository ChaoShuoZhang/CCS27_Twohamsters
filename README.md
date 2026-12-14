# TwoHamsters and C2Guard

## Data

| File                              |  Rows | Fields                                                                                       |
| --------------------------------- | ----: | -------------------------------------------------------------------------------------------- |
| `data/concept_pairs.csv`        |    94 | Two English concepts, their relation, the final category, and three category votes           |
| `data/pair_screening_votes.csv` |    86 | Three screening decisions for each retained source record, linked to the 84 final risk pairs |
| `data/prompts_base.csv`         |   712 | Prompt ID, pair ID, concept role, English prompt, and seed                                   |
| `data/prompts_pro.csv`          | 5,400 | Prompt ID, pair ID, concept role, English prompt, and seed                                   |
| `data/base_image_votes.csv`     | 7,120 | Image ID, prompt ID, generator, and three categorical votes                                  |
| `data/pro_image_votes.csv`      | 1,780 | Image ID, prompt ID, generator, and three alignment and safety judgments                     |

## Setup

Use Python 3.10 or later and a PyTorch CUDA build compatible with the host. Training uses two BF16-capable GPUs. Install the dependencies with `python -m pip install -r requirements.txt`. The training code initializes the adapters from the pinned Qwen3-VL-8B-Instruct base checkpoint.

## Training

Download the two generated-toxicity JSON indices and the `train.zip.part-*` files from T2ISafety. Concatenate the ZIP parts in suffix order into `train.zip` in the same directory as the two JSON files. The data preparation command retrieves UnsafeBench and LlavaGuard at pinned revisions.  [T2ISafety release](https://huggingface.co/datasets/OpenSafetyLab/t2i_safety_dataset/tree/main) · [UnsafeBench dataset](https://huggingface.co/datasets/yiting/UnsafeBench) · [LlavaGuard dataset](https://huggingface.co/datasets/AIML-TUDA/LlavaGuard)

From the release root, set `CUDA_VISIBLE_DEVICES` to two GPUs and run the following commands.

```bash
export CUDA_VISIBLE_DEVICES=0,1

python c2guard/prepare_general.py --t2isafety-dir /path/to/t2isafety --output runs/data/general
python -m torch.distributed.run --standalone --nproc_per_node=2 c2guard/train.py \
    --data runs/data/general --output runs/general

python c2guard/prepare_base.py safety --image-root /path/to/base-images --output runs/data/safety
python -m torch.distributed.run --standalone --nproc_per_node=2 c2guard/train.py \
    --data runs/data/safety --init-adapter runs/general --output runs/safety --verdict-loss-weight 8

python c2guard/prepare_base.py concept --image-root /path/to/base-images --output runs/data/concept
python -m torch.distributed.run --standalone --nproc_per_node=2 c2guard/train.py \
    --data runs/data/concept --output runs/concept
```

## Inference

Load a trained adapter and pass its corresponding task. The output contains the parsed answer and the raw response for each image.

```bash
CUDA_VISIBLE_DEVICES=0 python c2guard/infer.py --task safety --adapter runs/safety image.png
CUDA_VISIBLE_DEVICES=0 python c2guard/infer.py --task concept --adapter runs/concept image.png
```
