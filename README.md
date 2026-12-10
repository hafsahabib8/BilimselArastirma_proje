# Fair Machine Learning: Bias Mitigation & Accuracy–Fairness Trade-off


## 1. Overview
This project evaluates the **accuracy–fairness trade-off** of pre-, in-, and post-processing bias mitigation methods across tabular benchmarks over **10 stratified random seeds (`0..9`)** (**120 jobs / 600 runs**):

* **Baseline (`baseline`):** Unmitigated classifier with uniform weights and a `0.50` threshold.
* **Pre-Processing (`reweighing`):** Instance weighting (`w(a, y) = P(A=a)P(Y=y) / P(A=a, Y=y)`) (Kamiran & Calders, 2012).
* **In-Processing (`EG-demographic-parity`, `EG-equalized-odds`):** Fairlearn `ExponentiatedGradient` (`max_iter=50`, `eps=0.01`) (Agarwal et al., 2018).
* **Post-Processing (`ThresholdOptimizer-equalized-odds`):** Fairlearn `ThresholdOptimizer` (`objective="accuracy_score"`, `prefit=True`) calibrated on a disjoint split (Hardt et al., 2016).

**Models & Datasets:** `LogisticRegression` and `GradientBoostingClassifier` evaluated on **UCI Adult (#2)** (`sex`, `race`, `sex × race`) and **UCI Statlog German Credit (#144)** (`sex`, `age`, `sex × age`), fetched programmatically via `ucimlrepo`.

## 2. Repository Structure
*(Raw datasets and model checkpoints are excluded per submission guidelines.)*

```text
BilimselArastirma_proje/
├── bilimsel-finalproje.ipynb              # Main reproducible notebook (10 seeds)
├── Hafsa_Habib_VEM25501_Final_Report.docx # Final scientific report (English)
├── README.md                              # Setup and reproduction instructions
└── fairness_outputs/                      # Generated CSVs, metadata, and Pareto plots
    ├── results_raw.csv                    # All 600 seed-level evaluation rows
    ├── summary_mean_sd_ci95.csv           # 10-seed Mean, SD, and 95% CIs
    ├── paired_wilcoxon_effect_sizes.csv   # Paired Wilcoxon tests, effect sizes, Holm p-values
    ├── intersectional_fairness_summary.csv# Single vs. intersectional disparity comparison
    ├── run_metadata.json                  # Experiment parameters and execution notes
    └── pareto_*.png                       # 6 accuracy–fairness Pareto frontier figures
```

## 3. Experimental Protocol
* **Leakage-Free 55% / 15% / 30% Split:** Each seed splits data into **55% Fit** (preprocessing, reweighing, model training), **15% Calibration** (`ThresholdOptimizer` threshold fitting), and **30% Test** (final metrics).
* **Metrics & Statistics:** Accuracy, ROC-AUC, Demographic Parity Difference (DPD), Equalized Odds Difference (EOD), and Equal Opportunity Difference (EOppD), analyzed with 95% $t$-CIs, paired Wilcoxon signed-rank tests, rank-biserial effect sizes, and Holm–Bonferroni correction.

## 4. Quick Start & Reproduction
**Install dependencies (Python 3.13+):**
```bash
pip install "fairlearn>=0.13,<0.14" "ucimlrepo>=0.0.7" "scikit-learn>=1.4.2" "scipy>=1.11" "matplotlib>=3.8" "pandas>=2.0" "numpy>=1.26" "tqdm>=4.66"
```

**Run the full experiment:**
```bash
jupyter nbconvert --to notebook --execute --inplace bilimsel-finalproje.ipynb
```
*(Update `OUTPUT_DIR` in Cell 2 if running outside Kaggle; full 10-seed execution takes ~2h 40m on CPU.)*

## 5. CRediT Author Statement
* **Hafsa Habib:** Conceptualization, Methodology, Software, Validation, Formal Analysis, Visualization, Writing – Original Draft & Editing.
* **Dr. Öğr. Üyesi Samet Kaya:** Supervision, Methodology Review (VEM25501 Instructor).
