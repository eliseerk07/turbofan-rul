# Data

This project uses NASA's **C-MAPSS turbofan engine degradation** data (simulated run-to-failure data from the NASA Ames Prognostics Center of Excellence).

The raw files are not stored in this repo. To get them:

1. Download "NASA Turbofan Jet Engine Data Set" from Kaggle (kaggle.com/datasets/behrad3d/nasa-cmaps), or from the NASA Prognostics Data Repository.
2. Unzip it and copy these files into `data/raw/`:
   - `train_FD001.txt`
   - `test_FD001.txt`
   - `RUL_FD001.txt`

Each file is space-separated with no header. The 26 columns are: engine `unit`, `cycle`, three operating settings (`op1`–`op3`) and 21 sensors (`s1`–`s21`).

- **train**: 100 engines, each recorded from healthy until failure.
- **test**: 100 different engines, recorded up to some point before failure.
- **RUL**: the true number of cycles each test engine had left at its last recorded cycle.
