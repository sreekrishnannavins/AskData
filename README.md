# AskData

Upload a CSV file, ask a question in simple English, and get the answer as a table and chart.

## Features
- CSV upload and data table
- Bar charts by any text column
- Question box for total, average, highest and lowest

## Built with
Python, Streamlit, pandas, Plotly, scikit-learn (TF-IDF and Logistic Regression)

## How to run
    pip install -r requirements.txt
    streamlit run app.py

## Limitations
- Questions must include a text column name, such as "month" or "product"
- The model is trained on a small set of example questions
- It cannot filter yet, for example "only March"