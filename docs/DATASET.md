# Dataset

Dataset used in this project:

Dental Caries in Bitewing Radiographs (Mendeley Data)

Official dataset:
https://data.mendeley.com/datasets/4fbdxs7s7w/1

Associated paper:
https://pmc.ncbi.nlm.nih.gov/articles/PMC10844156/

Rule:
Only this dataset is used for this project phase.

## Local dataset status

Downloaded files available locally:

- 100 PNG images
- 1 COCO-format JSON annotation file
- README file

Important limitation:
The available dataset does not include official train/validation/test splits.
Therefore, this project will create an internal split from the 100 available images.

Planned split:
- Train: 70%
- Validation: 15%
- Test: 15%

Note:
The test set will be an internal hold-out test set, not an external independent test set.
