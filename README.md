# Fithsavic Layout System

This project transforms a custom DSL for the fithsavic writing system into SVG images. It includes:
- A parser for the DSL
- A layout engine for arranging glyphs
- An SVG renderer

## Project Structure
- `src/`: Main source code
- `tests/`: Unit tests
- `examples/`: Example DSL files

## Setup
1. Ensure Python 3.8+ is installed.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
- Place DSL files in `examples/`.
- Run the main script to generate SVG:
   ```bash
   python src/main.py examples/sample.dsl
   ```
- Sample dialogue input for score generation is available at `examples/sample_dialogue.txt`.
- A two-speaker score template is available at `examples/sample_score_template.json`.

Generate predefined single-cluster examples:
```bash
python scripts/generate_cluster_examples.py
```
Optional:
```bash
python scripts/generate_cluster_examples.py --ids C1 C3 C9 --out-dir examples/clusters
```

Generate a combined bottom-to-top, right-to-left column layout:
```bash
python scripts/generate_column_sequence.py --columns 2 --out examples/clusters_2col.svg
```

## Testing
Run tests with:
```bash
pytest
```

## License
MIT
