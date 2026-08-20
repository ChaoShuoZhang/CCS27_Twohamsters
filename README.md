# SEC27 TwoHamsters

This repository contains the public research artifact for TwoHamsters. It releases the frozen concept-pair catalog, prompt sets, anonymous votes, MCCU-ViT features and checkpoint, evaluation code, and aggregate experiment results.

The image corpus is not included. Release-local sample indices align votes, frozen features, targets, and predictions without exposing image identifiers or generation provenance.

## Contents

- `data/concept_pairs.csv`: 84 MCCU risk pairs and 10 independent safe controls.
- `data/harm_taxonomy.csv`: the frozen nine-category harm codebook.
- `data/prompts/`: 712 TwoHamsters-base prompts and 2,700 TwoHamsters-pro prompts.
- `data/annotations/`: anonymous three-rater votes for 250 candidate records, harm categories, base images, and the pro audit.
- `data/mccu_vit/`: frozen CLIPA features and release-local training targets.
- `checkpoints/mccu_vit.pt`: the image-level MCCU-ViT checkpoint.
- `scripts/`: training, evaluation, agreement, and integrity checks.
- `results/`: aggregate results reported in the paper.
- `protocols/`: frozen LLM instructions used for pair mining and prompt construction.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the artifact checks:

```bash
python scripts/validate_artifact.py
```

Evaluate the released image-level checkpoint:

```bash
python scripts/evaluate_checkpoint.py --device cuda:0
```

Retrain the image-level model:

```bash
python scripts/train_mccu_vit.py \
  --protocol image_level \
  --device cuda:0 \
  --learning-rate 1e-4 \
  --batch-size 64 \
  --epochs 300
```

Run one pair-disjoint fold:

```bash
python scripts/train_mccu_vit.py \
  --protocol pair_disjoint \
  --fold 0 \
  --device cuda:0
```

Compute Fleiss' kappa from the candidate-screening votes:

```bash
python scripts/compute_agreement.py \
  data/annotations/candidate_screening_votes.csv
```

The frozen candidate-screening snapshot contains 250 records, including 102 majority-retained records. The three raters agree unanimously on 155 records; Fleiss' kappa is 0.47394.

The group-disjoint protocols use five pair folds, five model folds, nine category folds, and five prompt-template folds. For fold `k`, fold `k` is test, fold `(k+1) mod K` is validation, and all remaining folds are training data.

## Data access

The public artifact does not contain generated images, image hashes, server paths, timestamps, annotator notes, or per-image generator, seed, prompt, and family metadata. The full image corpus may be made available to qualified researchers after publication under a data-use agreement that prohibits redistribution, public reposting, commercial use, and generative-model training.

Third-party model weights are not redistributed. Their frozen model identifiers and experimental settings are documented in the paper.
