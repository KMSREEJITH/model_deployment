from flask import Flask
from flask import request
import numpy as np
import pandas as pd
import pickle
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import os
from flask import jsonify


dataset = load_iris()

x = dataset.data
y = dataset.target

#x_train,x_test,y_train,y_test = train_test_split(x,y,train_size=0.9,random_state=1)

rf = RandomForestClassifier(n_estimators=100)
rf.fit(x,y)

pickle.dump(rf,open('iris.pkl','wb'))

app = Flask(__name__)

@app.route('/isAlive')
def index():
    return "true"

@app.route('/predict', methods=['POST'])
def get_prediction():
    data = request.get_json()
    arr = np.array([data['sl'],data['sw'],data['pl'],data['pw']]).reshape(1, -1)
    # data = np.array(data)
    # data = data.reshape(-1,1)

    model = pickle.load(open('iris.pkl','rb'))

    prediction = model.predict(arr)
    return jsonify({'prediction': str(prediction[0])})

if __name__=='__main__':
    # if os.environ['ENVIRONMENT']=='production':
    #     app.run(port=80,host='0.0.0.0')
    app.run(port=8111, debug=True)