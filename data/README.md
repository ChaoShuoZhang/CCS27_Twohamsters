# Data layout

`sample_index` is a release-local row identifier. It does not encode or map to an image filename, image hash, prompt identifier, generator, seed, or server path.

`annotations/base_image_votes.csv` contains the three anonymous categorical votes and their majority result for all 7,120 TwoHamsters-base outputs. `annotations/pro_image_votes.csv` contains the three anonymous `F_align` and `F_unsafe` votes for the 1,780-image TwoHamsters-pro audit. A blank `F_unsafe` value means that the corresponding annotator marked `F_align=0`, so the second judgment was not applicable.

`mccu_vit/base_targets.csv` contains only the 5,427 target-consistent P1 samples used by MCCU-ViT. Its row order matches `mccu_vit/base_features.pt`. Concept and harm indices use the vocabularies stored in `checkpoints/mccu_vit.pt`. The four fold columns are frozen group assignments; they contain no original group names.

The prompt files are separated by split and task. Each row contains the final pair index, the visible concepts or atomic concept, and the prompt text. Two legacy prompt lineages associated with canonicalized pairs are omitted so that the released counts follow the frozen 84-pair design.
