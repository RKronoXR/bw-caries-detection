# CariesWing-Detect Project Standards

## General
- Python >= 3.11
- Ubuntu
- Docker + NVIDIA GPU
- Git version control
- Editable Python package

## Folder organization
- configs/: configuration files
- data/: datasets
- docs/: documentation
- experiments/: experiment metadata
- outputs/: generated results (not versioned)
- scripts/: executable scripts only
- src/: reusable source code
- tests/: automated tests

## Git
- One logical change per commit.
- Keep the working tree clean before starting a new task.

## Naming
- snake_case for files and functions.
- PascalCase for classes.
- UPPER_CASE for constants.

## Experiments
- Every experiment receives a unique ID.
- Hyperparameters must be stored.
- Metrics must be reproducible.

## Models
- Model names:
  yolo11m_v001
  yolo11m_v002
  ...

## Documentation
- Every public module must include a docstring.
- Every important decision must be documented.

## Annotation strategy

The primary YOLO dataset will preserve the original 8-class annotation scheme:

- E0
- E1
- E2
- E3
- E4
- N1
- N2
- N3

Rationale:
- Preserve all original severity information.
- Enable severity classification directly with YOLO.
- Allow future binary detection datasets to be generated from the same source.
- Allow future generative AI datasets using lesion crops, approximate masks, bounding boxes, and severity metadata.

Primary model:
- YOLO11m detection with 8 classes.

Derived outputs planned:
- Binary caries masks from bounding boxes.
- Instance-level lesion crops.
- Metadata JSON per lesion.
- CSV files for downstream generative AI workflows.
