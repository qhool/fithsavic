# Fithsavic Layout System

This project transforms Fithsavic romanization into writing (SVG) and audio outputs. It includes:
- Romanization parsing and score generation
- A layout engine for arranging glyph clusters
- SVG and audio rendering pipelines

## Project Structure
- `src/`: Main source code
- `tests/`: Unit tests
- `examples/`: Example `.fir` romanization files and templates

## Setup
1. Ensure Python 3.8+ is installed.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Optional Dependencies
- `numpy` is optional at install time, but required for the NumPy-backed acoustic helpers in `src/speech/backends/acoustic_signal.py` and the related tests in `tests/speech/backends/test_acoustic_signal.py`.
- `ffmpeg` is optional, but needed for MP3 conversion and FLAC export paths.

## Hybrid Python + Conda Setup
The main repo workflow currently uses the project `venv`, while FEniCSx-based simulation work uses a separate Conda environment.

Machine-local Conda settings are stored in:
- `fithsavic.local.toml`

Current local keys:
```toml
[conda]
miniforge_path = "/path/to/miniforge3"
env_name = "fithsavic-fenicsx"
```

That file is intentionally gitignored because the Miniforge path is user/machine-specific.

Activate the Conda env with:
```bash
source /path/to/miniforge3/etc/profile.d/conda.sh
conda activate fithsavic-fenicsx
```

Run one-off commands inside the env with:
```bash
/path/to/miniforge3/bin/conda run -n fithsavic-fenicsx python ...
```

## Usage
- Sample dialogue input is available at `examples/sample_dialogue.fir`.
- A two-speaker score template is available at `examples/sample_score_template.json`.

Convert one or more `.fir` inputs to score/audio/SVG:
```bash
./firtool examples/sample_dialogue.fir --out-dir generated
```
Convert all example `.fir` files:
```bash
./firtool examples/*.fir --out-dir generated
```
For each input basename `name.fir`, this generates:
- `generated/name.score.json`
- `generated/name.wav`
- `generated/name.mp3`
- `generated/name.labels.txt` (Audacity labels)
- `generated/name.svg`
- `generated/name.tracks/`
  - `Sx.high.wav` (prosody line)
  - `Sx.low.wav` (semantic line)
  - `Sx.clack.wav` (clacks)
  - `labels/Sx.high.labels.txt`, `labels/Sx.low.labels.txt`, `labels/Sx.clack.labels.txt`

## Testing
Run tests with:
```bash
./.venv/bin/python -m pytest
```

Run the normally-skipped performance tests with:
```bash
ALL_TESTS=1 ./.venv/bin/python -m pytest
```

## License
GPL-3.0-or-later
