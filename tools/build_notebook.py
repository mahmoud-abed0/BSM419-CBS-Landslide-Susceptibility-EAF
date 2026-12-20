"""Builds Landslide_Susceptibility_Notebook.ipynb (a guided, step-by-step version of the pipeline)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md("# Earthquake-Triggered Landslide Susceptibility — East Anatolian Fault (2023)\n"
       "**BSM419 Geographic Information Systems — Final Project**\n\n"
       "This notebook runs the whole workflow step by step and shows the results.\n"
       "Before running it, put the Google Earth Engine exports in `data/raw/`:\n"
       "- `Landslide_Samples_EAF.csv` (500 landslide + 500 non-landslide points with 15 factors)\n"
       "- `Landslide_Factors_Stack_EAF.tif` (15-band factor raster)\n"),
    code("import sys, json\n"
         "sys.path.insert(0, 'src')\n"
         "import pandas as pd\n"
         "from IPython.display import Image, display\n"
         "import config\n"
         "pd.set_option('display.precision', 4)\n"
         "print(len(config.FEATURES), 'factors:', config.FEATURES)"),

    md("## 1. Data preparation\n"
       "Cleans the GEE points, writes **Inputs.txt** and **Label.txt**, and checks multicollinearity (VIF)."),
    code("import prepare_data\nprepare_data.main()"),
    code("df = pd.read_csv(config.DATASET_CSV)\n"
         "display(df.head())\n"
         "display(df.groupby('label')[config.FEATURES].mean().T)"),
    code("display(pd.read_csv('results/vif.csv'))\n"
         "display(Image('results/figures/correlation_matrix.png'))\n"
         "display(Image('results/figures/factor_boxplots.png'))\n"
         "display(Image('results/figures/sample_points.png'))"),

    md("## 2. Model training\n"
       "**Round 1:** six classifiers with default parameters.  \n"
       "**Round 2:** hyper-parameters tuned with **Particle Swarm Optimization** (`src/pso.py`), "
       "fitness = 5-fold cross-validated AUC on the training set.\n\n"
       "The full run (12 particles × 15 iterations) takes about 15–30 minutes. "
       "Use `['--fast']` for a quick test."),
    code("import train_models\ntrain_models.main([])          # or train_models.main(['--fast'])"),
    code("display(pd.read_csv('results/metrics_round1_default.csv', index_col=0))\n"
         "display(pd.read_csv('results/metrics_round2_pso.csv', index_col=0))\n"
         "print('Selected model:', json.load(open('results/metrics.json'))['best_model'])"),
    code("for f in ['roc_round1_default', 'roc_round2_pso', 'model_comparison', 'pso_convergence',\n"
         "          'confusion_matrices_round2', 'feature_importance']:\n"
         "    display(Image(f'results/figures/{f}.png'))"),

    md("## 3. Landslide susceptibility map\n"
       "The selected model predicts every pixel of the 15-band stack; probabilities are split into five "
       "classes with Jenks natural breaks."),
    code("import susceptibility_map\nsusceptibility_map.main()"),
    code("display(pd.read_csv('results/susceptibility_class_stats.csv'))\n"
         "for f in ['susceptibility_map_classes', 'susceptibility_map_probability', 'class_area_vs_events']:\n"
         "    display(Image(f'results/figures/{f}.png'))"),

    md("## 4. Report\nWrites `report/Final_Report.md` (and .docx / .html if pandoc is installed)."),
    code("import make_report\nmake_report.main()"),

    md("## 5. Web decision support system\n"
       "In a terminal:\n```\npython webapp/create_user.py admin\npython webapp/app.py\n```\n"
       "then open http://127.0.0.1:5000"),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, ROOT / "Landslide_Susceptibility_Notebook.ipynb")
print("Notebook written.")
