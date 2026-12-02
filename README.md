# IF3070 G14 - 6 November

This repository contains the team's classification and regression notebooks and
shared preprocessing code.

## Repository structure

```text
.
├── data/
│   ├── classification/       # Add train.csv and test.csv here
│   └── regression/           # Add train.csv and test.csv here
├── docs/                     # Project documentation
├── notebooks/
│   ├── classification/
│   │   └── notebook_klasifikasi.ipynb
│   └── regression/
│       └── notebook_regresi.ipynb
├── output/
│   ├── classification/       # Classification results and saved models
│   └── regression/           # Regression results and saved models
└── src/
    ├── models/               # Model implementations
    └── preprocessing.py      # Shared data preprocessing
```

## Data

Place each task's `train.csv` and `test.csv` in its matching `data/`
subdirectory. Dataset files are not included in this repository.

## Notebooks

Open the notebooks under `notebooks/`. They read datasets from `data/` and
write generated artifacts to the matching `output/` directory. Empty input and
output folders are kept in Git with `.gitkeep` files; dataset files and
generated results should not be committed.

The notebooks are still in progress. Their custom model and visualization
modules need to be added before all notebook sections can run end to end.
