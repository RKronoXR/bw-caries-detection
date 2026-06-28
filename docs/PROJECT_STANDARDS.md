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
