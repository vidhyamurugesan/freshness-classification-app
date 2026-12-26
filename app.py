import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

# Load the trained model once, when the app starts
MODEL_PATH = os.path.join(app.root_path, 'model', 'freshness_model.sav')
with open(MODEL_PATH, 'rb') as f:
    saved = pickle.load(f)

TEXTURES = ['Bumpy', 'Fuzzy', 'Rough', 'Smooth', 'Wrinkled']


def predict_freshness(item):
    if item['surface_texture'] not in TEXTURES:
        raise ValueError(f'surface_texture must be one of {TEXTURES}')

    # Safety rule: every item with mold in the training data was not fresh
    if item['mold_pct'] > 0:
        return 'Not fresh'

    # Same encoding and column order as in training
    row = pd.get_dummies(pd.DataFrame([item]), dtype=int)
    row = row.reindex(columns=saved['columns'], fill_value=0)

    return 'Not fresh' if saved['model'].predict(row)[0] == 1 else 'Fresh'


def get_number(name, low, high):
    """Read a number from the form (replaces ask_number)."""
    try:
        value = float(request.form.get(name, ''))
        if low <= value <= high:
            return value
    except ValueError:
        pass
    raise ValueError(f'{name} must be a number from {low} to {high}.')


def get_texture():
    """Read the surface texture from the form (replaces ask_texture)."""
    value = request.form.get('surface_texture', '').strip().title()
    if value in TEXTURES:
        return value
    raise ValueError(f'surface_texture must be one of: {", ".join(TEXTURES)}.')


@app.route('/', methods=['GET', 'POST'])
def home():
    result = None
    reason = None
    error = None

    # GET opens the page. POST means the form was submitted.
    if request.method == 'POST':
        try:
            item = {
                'wrinkle_score': get_number('wrinkle_score', 0, 10),
                'dark_spot_pct': get_number('dark_spot_pct', 0, 100),
                'mold_pct': get_number('mold_pct', 0, 100),
                'edge_smoothness': get_number('edge_smoothness', 0, 1),
                'surface_texture': get_texture(),
            }
            result = predict_freshness(item)
            if item['mold_pct'] > 0:
                reason = 'Mold was found on this item.'
        except ValueError as e:
            error = str(e)

    return render_template('index.html', textures=TEXTURES,
                           form=request.form, result=result, reason=reason, error=error)


@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """Predict many items at once, for the "Test the model" tab."""
    features = ['wrinkle_score', 'dark_spot_pct', 'mold_pct', 'edge_smoothness', 'surface_texture']
    try:
        items = pd.DataFrame(request.get_json())[features]
        # Same encoding and column order as in training
        rows = pd.get_dummies(items, dtype=int).reindex(columns=saved['columns'], fill_value=0)
        scores = saved['model'].decision_function(rows)   # above 0 means not fresh
        labels = saved['model'].predict(rows)
    except (KeyError, ValueError, TypeError):
        return jsonify(error='The items could not be read.'), 400

    # Safety rule: every item with mold in the training data was not fresh
    results = ['Not fresh' if mold > 0 or label == 1 else 'Fresh'
               for mold, label in zip(items['mold_pct'], labels)]
    return jsonify(results=results, scores=scores.tolist())


if __name__ == "__main__":
    app.run(debug=True)
