from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# Training data: example questions for each type
examples = {
    "sum": ["total sales by month", "sum of sales for each product",
            "how much did we sell in each month", "overall quantity per product",
            "add up the sales for every month", "show sales by product"],
    "mean": ["average sales by month", "mean quantity for each product",
             "what is the typical sales per month", "on average how much per product",
             "average quantity of every product", "mean sales per month"],
    "highest": ["which month had the highest sales", "which product sold the most",
                "what is the best month", "top product by quantity",
                "which product performed best", "maximum sales month"],
    "lowest": ["which month had the lowest sales", "which product sold the least",
               "what is the worst month", "bottom product by quantity",
               "which product performed worst", "minimum sales month",
               "which product is the weakest", "poorest month for sales"],
}

questions = []
labels = []
for label, sentences in examples.items():
    for sentence in sentences:
        questions.append(sentence)
        labels.append(label)

# Turn words into numbers, then learn which words mean what
model = make_pipeline(TfidfVectorizer(), LogisticRegression(alpha=0.1))
model.fit(questions, labels)


def predict_intent(question):
    return model.predict([question.lower()])[0]


if __name__ == "__main__":
    for q in ["Which month sold the best?",
              "Which product is weakest in sales?",
              "Average sales for each product",
              "Total quantity by month"]:
        print(q, "->", predict_intent(q))