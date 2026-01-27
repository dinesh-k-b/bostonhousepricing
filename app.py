import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn
from flask import Flask, request, app, jsonify, url_for, render_template

app = Flask(__name__)
model=pickle.load(open('regmodel.pkl', 'rb'))
ss = pickle.load(open('scaler.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict_api', methods=['POST'])
def predict_api():
    data = request.json['data']
    print(request.get_json())
    new_data = ss.transform(np.array(list(data.values())).reshape(1, -1))
    y_pred = model.predict(new_data)
    print(y_pred)
    return jsonify(y_pred[0])


@app.route('/predict', methods=['POST'])
def predict():
    data = [float(value) for value in request.form.values()]
    final_input = ss.transform(np.array(data).reshape(1,-1))
    print(final_input)
    op = model.predict(final_input)
    return render_template("home.html", prediction_text=f"The predicted house price is {op[0]}")



if __name__ == '__main__':
    app.run(debug=True)
