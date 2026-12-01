"""Prediction of a future match with the saved model.

The user only chooses two teams. The 32 variables required by the model are
computed from the match history by the same functions used for training.
"""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import sklearn

from ml.preprocessing import build_features, load_matches
from ml.train_model import DATASET, MODEL_PATH, file_hash

OUTCOMES = ['H', 'D', 'A']
RETRAIN = 'Run "python -m ml.train_model" in the project folder, then restart the app.'

_METRIC_NAMES = {
    'pts': 'points per match', 'bp': 'goals scored per match',
    'bc': 'goals conceded per match', 'tc': 'shots on target per match',
    'win': 'wins', 'nul': 'draws', 'def': 'defeats'}


class ModelUnavailable(RuntimeError):
    """The saved model is missing or does not fit this installation."""


class InvalidMatch(ValueError):
    """The requested fixture cannot be predicted."""


def feature_label(name):
    """Readable English name of a model variable."""
    if name == 'h2h_pts':
        return 'Head-to-head: home team points per meeting (last 5)'
    prefix, rest = name.split('_', 1)
    who = {'H': 'Home team', 'A': 'Away team', 'diff': 'Home minus away'}[prefix]
    if rest == 'rang':
        what = 'league position'
    elif rest == 'ppm':
        what = 'season points per match'
    elif rest == 'taux_lieu':
        venue = 'home' if prefix == 'H' else 'away'
        what = f'win rate in {venue} matches (last 19)'
    else:
        metric, window = rest.split('_')
        what = f'{_METRIC_NAMES[metric]} (last {window})'
    return f'{who}: {what}'


class Predictor:
    def __init__(self, dataset=DATASET, model_path=MODEL_PATH):
        if not model_path.exists():
            raise ModelUnavailable(f'No trained model was found. {RETRAIN}')
        try:
            bundle = joblib.load(model_path)
        except Exception as error:
            raise ModelUnavailable(f'The saved model cannot be read. {RETRAIN}') from error
        if bundle['sklearn_version'] != sklearn.__version__:
            raise ModelUnavailable(
                f"The model was saved with scikit-learn {bundle['sklearn_version']} but "
                f'version {sklearn.__version__} is installed. {RETRAIN}')
        if bundle['dataset_sha256'] != file_hash(dataset):
            raise ModelUnavailable(f'The dataset changed since the last training. {RETRAIN}')

        self.model = bundle['model']
        self.features = bundle['features']
        self.model_name = bundle['name']
        self.matches = load_matches(dataset)
        self.season = self.matches.Season.max()
        current = self.matches[self.matches.Season == self.season]
        self.teams = sorted(set(current.HomeTeam) | set(current.AwayTeam))
        self.last_date = self.matches.DateTime.max()

    # ------------------------------------------------------------------ public
    def validate(self, home, away):
        if not home or not away:
            raise InvalidMatch('Choose a home team and an away team.')
        unknown = [t for t in (home, away) if t not in self.teams]
        if unknown:
            raise InvalidMatch(f'Unknown team: {", ".join(unknown)}. '
                               f'Choose a team of the {self.season} season.')
        if home == away:
            raise InvalidMatch('The home and away teams must be different.')

    @lru_cache(maxsize=400)
    def predict(self, home, away):
        self.validate(home, away)
        row = self.feature_row(home, away)
        probabilities = self.model.predict_proba(row)[0]
        classes = list(self.model.classes_)
        probs = {c: float(probabilities[classes.index(c)]) for c in OUTCOMES}
        predicted = str(self.model.predict(row)[0])
        values = row.iloc[0]
        return {
            'home': home, 'away': away,
            'predicted': predicted,
            'probabilities': probs,
            'average': self._average_probabilities(),
            'factors': self._factors(row, predicted),
            'variables': [{'name': f, 'label': feature_label(f),
                           'value': None if pd.isna(values[f]) else float(values[f])}
                          for f in self.features],
            'teams': {'home': self._snapshot(home, values, 'H'),
                      'away': self._snapshot(away, values, 'A')},
            'meetings': self._meetings(home, away)}

    def feature_row(self, home, away):
        """Model input for a match played the day after the last known match."""
        df = self.matches
        pair = [home, away]
        # Matches that can influence the variables of this fixture
        useful = df[(df.Season == self.season) | df.HomeTeam.isin(pair)
                    | df.AwayTeam.isin(pair)]
        # The score of the future row is never used (past matches only)
        future = pd.DataFrame([{
            'Season': self.season, 'DateTime': self.last_date + pd.Timedelta(days=1),
            'HomeTeam': home, 'AwayTeam': away, 'FTHG': 0, 'FTAG': 0, 'FTR': 'D'}])
        history = pd.concat([useful, future], ignore_index=True)
        data = build_features(history, history[history.Season == self.season])
        return data.tail(1)[self.features].astype(float)

    # ----------------------------------------------------------------- details
    def _average_probabilities(self):
        """Probabilities when every variable equals its average (z = 0)."""
        classifier = self.model.named_steps['clf']
        scores = np.exp(classifier.intercept_ - classifier.intercept_.max())
        classes = list(classifier.classes_)
        return {c: float((scores / scores.sum())[classes.index(c)]) for c in OUTCOMES}

    def _factors(self, row, outcome, count=3):
        """Exact decomposition of the logistic regression score of ``outcome``."""
        imputed = self.model.named_steps['imp'].transform(row)
        z = self.model.named_steps['sc'].transform(imputed)[0]
        classifier = self.model.named_steps['clf']
        index = list(classifier.classes_).index(outcome)
        weights = classifier.coef_[index] - classifier.coef_.mean(axis=0)
        effects = weights * z
        order = np.argsort(effects)

        def describe(i):
            raw = row.iloc[0, i]
            return {'name': self.features[i], 'label': feature_label(self.features[i]),
                    'value': None if pd.isna(raw) else float(raw),
                    'used': float(imputed[0, i]),
                    'effect': float(effects[i])}

        return {'for': [describe(i) for i in order[::-1][:count] if effects[i] > 0],
                'against': [describe(i) for i in order[:count] if effects[i] < 0]}

    def _snapshot(self, team, values, prefix):
        df = self.matches
        played = df[(df.HomeTeam == team) | (df.AwayTeam == team)].tail(5)
        results = []
        for m in played.itertuples():
            at_home = m.HomeTeam == team
            scored, conceded = (m.FTHG, m.FTAG) if at_home else (m.FTAG, m.FTHG)
            results.append({
                'result': 'W' if scored > conceded else 'D' if scored == conceded else 'L',
                'text': f'{m.DateTime:%d %b %Y}: {m.HomeTeam} {m.FTHG}-{m.FTAG} {m.AwayTeam}'})

        def value(name):
            v = values.get(f'{prefix}_{name}')
            return None if v is None or pd.isna(v) else float(v)

        season = df[df.Season == self.season]
        home, away = season[season.HomeTeam == team], season[season.AwayTeam == team]
        points = int(3 * ((home.FTR == 'H').sum() + (away.FTR == 'A').sum())
                     + (home.FTR == 'D').sum() + (away.FTR == 'D').sum())
        return {'name': team, 'form': results, 'points': points,
                'played': len(home) + len(away), 'rank': value('rang'),
                'points_5': value('pts_5'), 'scored_5': value('bp_5'),
                'conceded_5': value('bc_5'), 'on_target_5': value('tc_5'),
                'venue_win_rate': value('taux_lieu')}

    def _meetings(self, home, away):
        df = self.matches
        both = df[((df.HomeTeam == home) & (df.AwayTeam == away))
                  | ((df.HomeTeam == away) & (df.AwayTeam == home))].tail(5)
        return [{'date': f'{m.DateTime:%d %b %Y}', 'home': m.HomeTeam, 'away': m.AwayTeam,
                 'score': f'{m.FTHG}-{m.FTAG}'} for m in both.iloc[::-1].itertuples()]

    def standings(self):
        """Teams of the current season ordered by points, goal difference, goals."""
        season = self.matches[self.matches.Season == self.season]
        table = []
        for team in self.teams:
            h, a = season[season.HomeTeam == team], season[season.AwayTeam == team]
            points = (3 * ((h.FTR == 'H').sum() + (a.FTR == 'A').sum())
                      + (h.FTR == 'D').sum() + (a.FTR == 'D').sum())
            scored = h.FTHG.sum() + a.FTAG.sum()
            conceded = h.FTAG.sum() + a.FTHG.sum()
            table.append((int(points), int(scored - conceded), int(scored), team))
        return [t[-1] for t in sorted(table, reverse=True)]
