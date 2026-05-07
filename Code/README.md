# STAT3006 Assignment 03

This workspace contains the report draft and the reproducible notebook for the empirical regression part.

## Files

- `SubmitFile/49109706_Assignment3.tex` - LaTeX report draft with theory answers and code appendix
- `Code/Q1_self.ipynb` - Notebook containing the robustness experiment for Question 1
- `Code/plot/` - folder where the notebook saves generated figures (`q1_model_fits.png`, `q1_epsilon_sensitivity.png`)

## How to run

1. Activate the project virtual environment if needed.
2. Open `Code/Q1_self.ipynb` in VS Code and run the cells in order.
3. The notebook produces the fitted curves, printed metrics, and the epsilon-sensitivity plot directly in the notebook output and saves the main figures to `Code/plot/`.

Tips (A2-style): the notebook follows a compact structure: Motivation → Methods → Experiments → Results → Conclusions. Run all cells top-to-bottom to reproduce the figures and the `epsilon_summary` table.

## Notes

- The report draft is written in English and keeps major section headings unnumbered.
- The theoretical answers are written directly in the LaTeX file.
- The empirical section is structured to match the assignment requirements and is driven by the notebook.
