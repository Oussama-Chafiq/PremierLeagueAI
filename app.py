"""Premier League AI - Match Predictor (Flask application).

Launch from the project folder:   python app.py
Then open http://127.0.0.1:5000
"""
import json

from flask import Flask, redirect, render_template, request, url_for

from ml.predict import InvalidMatch, ModelUnavailable, Predictor, feature_label
from ml.train_model import METRICS_PATH

OUTCOME_NAMES = {'H': 'Home win', 'D': 'Draw', 'A': 'Away win'}
SHORT_NAMES = {
    'Arsenal': 'ARS', 'Aston Villa': 'AVL', 'Brentford': 'BRE', 'Brighton': 'BHA',
    'Burnley': 'BUR', 'Chelsea': 'CHE', 'Crystal Palace': 'CRY', 'Everton': 'EVE',
    'Leeds': 'LEE', 'Leicester': 'LEI', 'Liverpool': 'LIV', 'Man City': 'MCI',
    'Man United': 'MUN', 'Newcastle': 'NEW', 'Norwich': 'NOR', 'Southampton': 'SOU',
    'Tottenham': 'TOT', 'Watford': 'WAT', 'West Ham': 'WHU', 'Wolves': 'WOL'}


def reading(value, name):
    """Format the value of a model variable for humans."""
    if value is None:
        return 'no data'
    if name.endswith('taux_lieu'):
        return f'{value * 100:.0f}%'
    if name.endswith(('rang', 'win_5', 'nul_5', 'def_5')):
        return f'{value:+.0f}' if name.startswith('diff') else f'{value:.0f}'
    return f'{value:+.2f}' if name.startswith('diff') else f'{value:.2f}'


def create_app(predictor=None):
    app = Flask(__name__)
    state = {'predictor': predictor, 'metrics': None, 'error': None}

    try:
        state['predictor'] = predictor or Predictor()
        state['metrics'] = json.loads(METRICS_PATH.read_text(encoding='utf-8'))
    except (ModelUnavailable, OSError, ValueError) as error:
        state['error'] = str(error)

    app.jinja_env.globals.update(outcome_names=OUTCOME_NAMES, feature_label=feature_label)
    # Neutral monograms are used instead of club crests (trademarks)
    app.jinja_env.filters['short'] = lambda team: SHORT_NAMES.get(team, team[:3].upper())
    app.jinja_env.filters['reading'] = reading
    app.jinja_env.filters['pct'] = lambda value, digits=1: f'{value * 100:.{digits}f}%'

    @app.before_request
    def require_model():
        if state['error'] and request.endpoint != 'static':
            return render_template('error.html', code=503, title='The model is not ready',
                                   message=state['error'], offline=True), 503
        return None

    @app.context_processor
    def shared():
        return {'metrics': state['metrics'], 'predictor': state['predictor']}

    def picker(home='', away='', error=None, status=200):
        return render_template('prediction.html', teams=state['predictor'].teams,
                               home=home, away=away, error=error), status

    @app.get('/')
    def index():
        predictor_ = state['predictor']
        first, second = predictor_.standings()[:2]
        metrics = state['metrics']
        selected = next(m for m in metrics['models'] if m['selected'])
        return render_template('index.html', sample=predictor_.predict(first, second),
                               selected=selected, references=metrics['references'])

    @app.route('/predict', methods=['GET', 'POST'])
    def predict():
        if request.method == 'GET':
            return picker(request.args.get('home', ''), request.args.get('away', ''))
        home = request.form.get('home', '').strip()
        away = request.form.get('away', '').strip()
        try:
            state['predictor'].validate(home, away)
        except InvalidMatch as error:
            return picker(home, away, str(error), 400)
        return redirect(url_for('results', home=home, away=away), code=303)

    @app.get('/results')
    def results():
        home = request.args.get('home', '').strip()
        away = request.args.get('away', '').strip()
        if not home and not away:
            return redirect(url_for('predict'))
        try:
            prediction = state['predictor'].predict(home, away)
        except InvalidMatch as error:
            return picker(home, away, str(error), 400)
        return render_template('results.html', p=prediction)

    @app.get('/analytics')
    def analytics():
        metrics = state['metrics']
        selected = next(m for m in metrics['models'] if m['selected'])
        importance = [{'label': feature_label(i['feature']), 'value': i['value']}
                      for i in metrics['importance']]
        chart_data = {'models': metrics['models'], 'references': metrics['references'],
                      'test_counts': metrics['split']['test_counts'],
                      'importance': importance}
        return render_template('analytics.html', selected=selected, chart_data=chart_data)

    @app.get('/about')
    def about():
        selected = next(m for m in state['metrics']['models'] if m['selected'])
        return render_template('about.html', selected=selected)

    @app.errorhandler(404)
    def not_found(_):
        return render_template('error.html', code=404, title='Page not found',
                               message='This address does not exist.'), 404

    @app.errorhandler(405)
    def wrong_method(_):
        return render_template('error.html', code=405, title='Action not allowed',
                               message='Use the pages of the application.'), 405

    @app.errorhandler(500)
    def server_error(_):
        return render_template('error.html', code=500, title='Something went wrong',
                               message='The error is detailed in the terminal window.'), 500

    return app


if __name__ == '__main__':
    create_app().run(host='127.0.0.1', port=5000)
