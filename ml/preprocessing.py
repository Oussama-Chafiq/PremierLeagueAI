"""Data cleaning and feature engineering.

This is the logic of notebooks/ML_prediction_football.ipynb (sections 1, 2, 3
and 5), organised as functions so that training and web predictions share it.
Every feature of a match is computed from PREVIOUS matches only.
"""
import numpy as np
import pandas as pd

MODEL_START = '2000-01'   # first season with match statistics
TEST_START = '2018-19'    # first season of the test set
META_COLUMNS = ['Season', 'DateTime', 'HomeTeam', 'AwayTeam', 'FTR']
REQUIRED_COLUMNS = META_COLUMNS + ['FTHG', 'FTAG', 'HS', 'AS', 'HST', 'AST']


def load_matches(path):
    """Read the dataset, sort it by date and neutralise impossible shot counts."""
    df = pd.read_csv(path, encoding='cp1252')
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f'Columns missing from {path}: {", ".join(missing)}')
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    df = df.sort_values(['DateTime', 'HomeTeam']).reset_index(drop=True)
    # There cannot be more shots on target than shots
    bad = inconsistent_shots(df)
    df.loc[bad, ['HS', 'AS', 'HST', 'AST']] = np.nan
    return df


def inconsistent_shots(df):
    return (df['HST'] > df['HS']) | (df['AST'] > df['AS'])


def form_features(df):
    """Recent form and home/away performance of both teams (notebook 3.1)."""
    # One row per team and per match
    def side(prefix):
        scored, conceded = ('FTHG', 'FTAG') if prefix == 'Home' else ('FTAG', 'FTHG')
        t = pd.DataFrame({'id': df.index, 'team': df[prefix + 'Team'], 'lieu': prefix,
                          'bp': df[scored], 'bc': df[conceded],
                          'tc': df['HST' if prefix == 'Home' else 'AST']})
        t['win'] = (t.bp > t.bc).astype(int)
        t['nul'] = (t.bp == t.bc).astype(int)
        t['def'] = (t.bp < t.bc).astype(int)
        t['pts'] = 3 * t.win + t.nul
        return t

    long = pd.concat([side('Home'), side('Away')]).sort_values(['id', 'lieu'])

    def past(groups, col, n, agg='mean'):
        # shift(1): the current match is excluded (no data leakage)
        return long.groupby(groups)[col].transform(
            lambda s: s.shift(1).rolling(n, min_periods=1).agg(agg))

    for n in (5, 10):
        for c in ['pts', 'bp', 'bc', 'tc']:
            long[f'{c}_{n}'] = past('team', c, n)
    for c in ['win', 'nul', 'def']:
        long[f'{c}_5'] = past('team', c, 5, 'sum')
    # Win rate of the team in the same venue (home or away), last 19 matches
    long['taux_lieu'] = past(['team', 'lieu'], 'win', 19)

    feats = [c for c in long.columns if c.endswith(('_5', '_10'))] + ['taux_lieu']
    data = df[META_COLUMNS].copy()
    for venue, p in [('Home', 'H_'), ('Away', 'A_')]:
        data = data.join(long[long.lieu == venue].set_index('id')[feats].add_prefix(p))
    return data


def standings_features(df):
    """League rank and points per match BEFORE each match (notebook 3.2)."""
    ranks = {}
    for _, s in df.groupby('Season'):
        teams = sorted(set(s.HomeTeam) | set(s.AwayTeam))
        t = pd.DataFrame(0, index=teams, columns=['pts', 'diff', 'bp', 'j'])
        for _, day in s.groupby(s.DateTime.dt.date):
            score = t.pts * 1_000_000 + t['diff'] * 1_000 + t.bp
            rank = score.rank(ascending=False, method='min')
            ppm = t.pts / t.j.replace(0, np.nan)
            for i, r in day.iterrows():
                ranks[i] = (rank[r.HomeTeam], rank[r.AwayTeam],
                            ppm[r.HomeTeam], ppm[r.AwayTeam])
            for _, r in day.iterrows():       # table updated after the match day
                for team, a, b in [(r.HomeTeam, r.FTHG, r.FTAG),
                                   (r.AwayTeam, r.FTAG, r.FTHG)]:
                    t.loc[team] += [3 if a > b else int(a == b), a - b, a, 1]
    return pd.DataFrame.from_dict(ranks, orient='index',
                                  columns=['H_rang', 'A_rang', 'H_ppm', 'A_ppm'])


def head_to_head_feature(df):
    """Average points of the home team in the last 5 meetings (notebook 3.3)."""
    history, values = {}, []
    for r in df.itertuples():
        key = frozenset([r.HomeTeam, r.AwayTeam])
        previous = history.get(key, [])[-5:]
        pts = [1 if g is None else (3 if g == r.HomeTeam else 0) for g in previous]
        values.append(np.mean(pts) if pts else np.nan)
        winner = r.HomeTeam if r.FTR == 'H' else r.AwayTeam if r.FTR == 'A' else None
        history.setdefault(key, []).append(winner)
    return pd.Series(values, index=df.index, name='h2h_pts')


def build_features(df, standings_matches=None):
    """Return one row per match of ``df`` with the 36 candidate features.

    ``standings_matches`` limits the (slow) league table computation to some
    rows, for example the current season when only one new match is needed.
    """
    data = form_features(df)
    data = data.join(standings_features(df if standings_matches is None
                                        else standings_matches))
    data['h2h_pts'] = head_to_head_feature(df)
    for c in ['pts_5', 'pts_10', 'bp_10', 'bc_10', 'tc_10', 'rang', 'ppm']:
        data['diff_' + c] = data['H_' + c] - data['A_' + c]
    return data


def candidate_columns(data):
    return [c for c in data.columns if c not in META_COLUMNS]


def modelling_data(df):
    """Feature table restricted to the seasons used for modelling."""
    data = build_features(df)
    return data[data.Season >= MODEL_START].reset_index(drop=True)


def select_features(train, columns, threshold=0.90):
    """Drop redundant variables, using the training set only (notebook 5)."""
    corr = train[columns].corr().abs()
    removed, kept = {}, []
    for c in columns:
        close = [g for g in kept if corr.loc[c, g] > threshold]
        if close:
            removed[c] = (close[0], round(float(corr.loc[c, close[0]]), 3))
        else:
            kept.append(c)
    return kept, removed
