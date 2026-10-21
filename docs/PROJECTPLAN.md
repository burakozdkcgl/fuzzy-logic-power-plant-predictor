# Target Project Structure

- **`data/`**: Stores both raw and processed datasets.
  - `raw/`: Unaltered original data (`power_plant_raw.csv`).
  - `processed/`: Cleaned 70/30 train-test splits and training set summary statistics.

- **`docs/`**: Project documentation, assignment guidelines (`PROJECT.md`), and planning notes.

- **`experiments/`**: Individual JSON configuration files (e.g. `01_baseline.json`, `02_tuned.json`). Each file defines a distinct trial: membership function boundaries, 27 fuzzy rules, and Sugeno consequent parameters for easy tuning without altering core logic.

- **`core/`**: Core mathematical algorithms and engines for fuzzy inference.
  - Implements membership function evaluations, Mamdani inference (min-max-centroid), Sugeno inference (weighted average), evaluation metric calculations, and visualization utilities.

- **`tools/`**: Standalone automation utilities for data fetching and preprocessing tasks.

- **`outputs/`**: Generated artifacts produced during experiment runs, including 3D surface plots, error graphs, and evaluation summary tables.

- **`web/`**: Interactive simulation web application (Streamlit) for live parameter adjustments and real-time Mamdani vs. Sugeno prediction comparisons.

- **`main.py`**: CLI entry point to execute experiments, run evaluations, and generate outputs end-to-end.

- **`requirements.txt`**: List of required Python dependencies for the project.

- **`.gitignore`**: Git exclusion rules to prevent tracking caches, virtual environments, and temporary files.
