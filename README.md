# Muffin Cat Wages War on Mazes
**Exploratory eye-tracking pilot | Python | Visual search**

This experiment investigated how short-form video exposure relates to maze-search behavior. Seven participants completed 42 maze trials. The pipeline reconciles message, fixation and sample exports; segments maze windows; validates gaze quality; and generates fixation and route-based visualizations. Both video conditions showed longer maze-display times after exposure, with different search patterns across maze stimuli. Display duration is not exact reaction time, answer accuracy was unavailable, and the small sample and potential confounds prevent causal conclusions.

## Source and reproducibility
Four Python scripts are included. The pipeline was written for the original pilot geometry, input schema and reference counts, not as a general-purpose analysis of any eye-tracking dataset. AI-assisted visualization/code-completion was documented in the original project.

- `analyze.py`: preprocess exports, trial metrics and gaze quality.
- `analyze_overlays.py`: classify gaze relative to maze geometry.
- `presentation_results.py`: generate summaries and chart types from precomputed aggregate inputs.
- `run_all.py`: orchestrate analysis and validate against original reference outputs.

Use Python 3.12 and install requirements in a virtual environment:

```sh
python -m pip install -r requirements.txt
```

The pipeline expects authorized private UTF-16 tab-delimited exports named `all_messages.xls`, `all_fixations.xls`, `all_samples.xls` in `raw_exports/`; six authorized stimulus images under `maze_images/`; and the original reference CSVs in `reference/` (group_summary.csv, paired_stage_route_summary.csv, maze_group_summary.csv, maze_answer_key.csv). Those files are deliberately not included. Run only if authorized to access all inputs:

```sh
python run_all.py
```

For authorized aggregate-only reproduction:

```sh
python presentation_results.py --eye-data reference --spatial-data reference --output-dir results/presentation
```

## Validation status
All Python files passed syntax parsing. The recovered presentation script ran with privately held frozen aggregate reference inputs and all four supplied review charts matched the regenerated chart SHA-256 hashes exactly. This verifies chart regeneration from frozen aggregates, not raw-data analysis. The raw exports were not available for end-to-end reproduction.

## Privacy
Do not commit individual gaze data, participant identifiers, scanpaths, stimuli, original reference CSVs, small-cell results or generated outputs unless release is specifically authorized. Full research paper remains private. Raw-data outputs and references are excluded by default; do not override ignore rules. No participant-level files are included in this release.
