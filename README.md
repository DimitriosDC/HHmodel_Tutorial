# Interactive Hodgkin-Huxley Exercise

A browser-based computational neuroscience exercise for exploring how the classical Hodgkin-Huxley model responds to injected current.

Students can run the notebook directly in the browser with JupyterLite, change the input current with widgets, inspect voltage traces and ionic currents, and build F-I curves.

## What is included

```text
hh-interactive-exercise/
├── README.md
├── requirements.txt
├── requirements-deploy.txt
├── .nojekyll
├── .github/workflows/deploy.yml
└── content/
    ├── README.md
    ├── notebooks/
    │   └── HH_Input_Current_FI_Curve_Exercise.ipynb
    └── src/
        └── hh_model.py
```

## Scientific content

The notebook covers:

- the classical Hodgkin-Huxley membrane equation;
- sodium, potassium, and leak currents;
- gating variables `m`, `h`, and `n`;
- voltage responses to different injected currents;
- spike detection using upward threshold crossings;
- F-I curve computation.

The default parameters are the classical squid giant axon HH values:

| Parameter | Value | Unit |
|---|---:|---|
| `C_m` | 1.0 | microF/cm² |
| `g_Na` | 120.0 | mS/cm² |
| `g_K` | 36.0 | mS/cm² |
| `g_L` | 0.3 | mS/cm² |
| `E_Na` | 50.0 | mV |
| `E_K` | -77.0 | mV |
| `E_L` | -54.387 | mV |

## Run locally

Create and activate a virtual environment, then install the local requirements:

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows PowerShell

pip install -r requirements.txt
jupyter lab
```

Open:

```text
content/notebooks/HH_Input_Current_FI_Curve_Exercise.ipynb
```

## Build the JupyterLite site locally

```bash
pip install -r requirements-deploy.txt
jupyter lite build --contents content --output-dir dist
python -m http.server 8000 --directory dist
```

Then open:

```text
http://localhost:8000/lab/index.html
```

## Deploy to GitHub Pages

1. Create a new GitHub repository.
2. Upload the contents of this folder.
3. Go to **Settings → Pages**.
4. Under **Build and deployment**, select **GitHub Actions**.
5. Push to the `main` branch.
6. The site will be published at:

```text
https://YOUR_GITHUB_USERNAME.github.io/YOUR_REPOSITORY_NAME/lab/index.html
```

## Notes

- The notebook uses only NumPy, Matplotlib, and ipywidgets.
- The model is simulated with RK4 by default for numerical stability.
- The F-I curve discards an initial transient period before counting spikes.
- This is a teaching notebook, not a fitted biophysical model of a particular mammalian cell type.
