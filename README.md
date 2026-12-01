# Premier League AI – Match Predictor

Web application built on the Machine Learning project of **Chafiq Oussama** and
**Eljaati Yahya** (4IIR, EMSI Marrakech). It estimates whether a Premier League
match ends in a home win (H), a draw (D) or an away win (A).

Academic project, not affiliated with the Premier League or any club. Teams are
shown with neutral monograms instead of official crests (registered trademarks).

## Technologies

| Part | Tools |
|---|---|
| Machine Learning | Python, Pandas, NumPy, Scikit-learn, Joblib |
| Web server | Flask |
| Interface | HTML5, CSS3, JavaScript, Chart.js 4.4.9 |

Chart.js, the Barlow fonts and the icons (Lucide) are stored in `static/`, so the
application works without an internet connection once the libraries are installed.

## Project structure

```
PremierLeagueAI/
├── app.py                  Flask routes
├── requirements.txt
├── README.md
├── ml/
│   ├── preprocessing.py    cleaning and feature engineering (notebook logic)
│   ├── train_model.py      training, evaluation, saving
│   └── predict.py          prediction of a match chosen in the web page
├── models/
│   ├── trained_model.pkl   saved pipeline (created by train_model.py)
│   └── metrics.json        figures shown in the application (same script)
├── data/dataset.csv        the project dataset (results.csv)
├── notebooks/ML_prediction_football.ipynb
├── templates/              pages: index, prediction, results, analytics, about
└── static/                 css, js, images, fonts
```

## Installation on Windows (CMD)

Requirement: Python 3.10 or newer. Check with `python --version`.

Open **Command Prompt (CMD)**. Unzip the project, then go into its folder.
Adapt the path to the place where you unzipped it:

```bat
cd /d "%USERPROFILE%\Downloads\PremierLeagueAI"
```

If File Explorer created `PremierLeagueAI\PremierLeagueAI`, go into the inner
folder, the one that contains `app.py`.

Create a virtual environment and install the dependencies (first time only):

```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Using your existing environment instead of a new one:

```bat
"%USERPROFILE%\AI_Projects\ai_env\Scripts\activate.bat"
pip install -r requirements.txt
```

In a **PowerShell** terminal (default in VS Code), activate with
`.venv\Scripts\Activate.ps1`, or with
`& "$env:USERPROFILE\AI_Projects\ai_env\Scripts\Activate.ps1"`.

## Train the model (first time)

```bat
python -m ml.train_model
```

The script reproduces the notebook, then writes `models\trained_model.pkl` and
`models\metrics.json`. It ends with:

```
Selected model     : Logistic Regression {'C': 0.001}
Validation accuracy: 0.5260
Test accuracy      : 0.5307
```

Run it again after changing the dataset or the scikit-learn version. The
application checks both and displays "The model is not ready" until you do.

The model is loaded once, with `joblib.load`, when the application starts. No
training happens during a prediction. Only open `.pkl` files that you created or
trust.

## Launch the application

```bat
python app.py
```

Open <http://127.0.0.1:5000> in a browser. Keep the terminal open. Stop with
`Ctrl + C`.

Next sessions:

```bat
cd /d "%USERPROFILE%\Downloads\PremierLeagueAI"
.venv\Scripts\activate.bat
python app.py
```

## Use the prediction page

1. Open **Predict a match**.
2. Choose a home team and an away team (the same team cannot be chosen twice).
3. Click **Predict Match**.

The result page shows the predicted outcome, the three probabilities, the
variables that weigh the most, the recent form of both teams, their latest
meetings and the 32 values sent to the model.

## How a prediction is computed

The model needs 32 variables that no user can reasonably type (form, league
position, head-to-head, and so on). The application therefore:

1. adds a fictive fixture dated one day after the last match of the dataset
   (10 April 2022);
2. computes its variables with the **same functions** as training, from earlier
   matches only (the fictive row has no influence on its own variables);
3. replaces missing values by the training medians and standardises them
   (inside the saved pipeline);
4. calls `predict` and `predict_proba`.

Only the 20 teams of the 2021-22 season are offered, because league position
needs the current table.

## Method and results

| Element | Value |
|---|---|
| Dataset | 11,113 matches, 1993-94 to 2021-22 |
| Modelling | 8,289 matches from 2000-01 (statistics are missing before) |
| Variables | 36 built from past matches, 32 kept (correlation threshold 0.90) |
| Split | train 2000-01 to 2017-18 (6,840), test 2018-19 to 2021-22 (1,449) |
| Validation | `TimeSeriesSplit(5)` with `GridSearchCV`, criterion accuracy |
| Selected model | Logistic Regression, C = 0.001 |

| Test results | Accuracy | Precision | Recall | F1 (macro) |
|---|---|---|---|---|
| Logistic Regression (selected) | 53.07% | 35.65% | 44.13% | 38.71% |
| K-Nearest Neighbors | 51.55% | | | |
| Decision Tree | 51.48% | | | |
| Random Forest | 52.17% | | | |
| Rule: best-ranked team wins | 51.07% | | | 38.13% |
| Rule: always home win | 43.27% | | | 20.13% |

The complete table is on the **Model analytics** page. These values were obtained
with scikit-learn 1.9.1 and the main scores were identical with 1.5.0. Some
variants can differ slightly between versions.

As in the last cell of the notebook, the model used by the application is the
selected pipeline **refitted on all 8,289 matches**. The scores above belong to
the version trained on the training set only.

The probability check on the analytics page (log loss, calibration tables) was
added by the web project. It is not part of the notebook.

## Limitations

- The selected model never predicted a draw on the test set.
- The gain over simple rules is small.
- No comparison with betting odds: the dataset has no odds.
- No information about players, injuries or transfers.
- Data stops on 10 April 2022 and covers Premier League matches only.
- Probabilities are approximations; away wins were underestimated in the higher
  ranges on the test seasons.

## The notebook

`notebooks/` holds a copy of the notebook for reference. The application does not
modify it. It reads a file named `results.csv` in its own folder. To run it from
this project:

```bat
copy data\dataset.csv notebooks\results.csv
```

## Troubleshooting

| Message or problem | Solution |
|---|---|
| `python` is not recognized | Install Python and tick "Add python.exe to PATH", or try `py` |
| `No module named 'flask'` (or another library) | Activate the environment, then `pip install -r requirements.txt` |
| `No module named 'ml'` | Run the command from the folder that contains `app.py` |
| "The model is not ready" | `python -m ml.train_model`, then restart `python app.py` |
| Port 5000 already in use | Close the other application, or change `port=5000` at the end of `app.py` |
| A page does not change after editing a template | Stop and restart `python app.py` |
