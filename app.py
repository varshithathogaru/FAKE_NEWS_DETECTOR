from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

models = {
    "Passive Aggressive": "models/model.pkl",
    "Logistic Regression": "models/logistic_regression.pkl",
    "Naive Bayes": "models/naive_bayes.pkl",
    "Random Forest": "models/random_forest.pkl"
}

# Load default model
model = pickle.load(open(models["Passive Aggressive"], "rb"))
vectorizer = pickle.load(open("models/vector.pkl", "rb"))



@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    news = request.form["news"].strip()  # remove extra spaces
    
    # Check input length
    if len(news.split()) < 3:
        result = "Please enter a valid news headline."
    else:
        vect_news = vectorizer.transform([news])
        prediction = model.predict(vect_news)[0]
        result = "Real News ✅" if prediction == 1 else "Fake News ❌"
    
    return render_template("result.html", prediction=result, news=news)



if __name__ == "__main__":
    app.run(debug=True,port=5001)
