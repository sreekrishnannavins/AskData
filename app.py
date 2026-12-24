import streamlit as st
import pandas as pd
import plotly.express as px
from model import predict_intent

st.title("AskData")
st.write("Upload a CSV file to see your data.")

file = st.file_uploader("Choose a CSV file", type="csv")

if file is not None:
    data = pd.read_csv(file)
    st.dataframe(data)

    text_columns = list(data.select_dtypes(exclude="number").columns)
    number_columns = list(data.select_dtypes(include="number").columns)

    st.subheader("Make a chart")
    x = st.selectbox("Group by", text_columns)
    y = st.selectbox("Value to add up", number_columns)

    if x and y:
        totals = data.groupby(x, sort=False)[y].sum().reset_index()
        st.plotly_chart(px.bar(totals, x=x, y=y), key="main_chart")

    st.subheader("Ask a question")
    question = st.text_input("Type your question and press Enter").lower()

    if question:
        group = next((c for c in text_columns if c.lower() in question), None)
        value = next((c for c in number_columns if c.lower() in question), None)

        if group is None or not number_columns:
            st.warning("Please mention a column name, like 'month' or 'product'.")
        else:
            if value is None:
                value = number_columns[0]

            intent = predict_intent(question)
            st.caption(f"Model understood: {intent}. Using column: {value}")

            operation = "sum"
            if intent == "mean" or "average" in question:
                operation = "mean"

            result = data.groupby(group, sort=False)[value].agg(operation).reset_index()

            if intent == "highest":
                best = result.loc[result[value].idxmax()]
                st.success(f"Highest: {best[group]} ({best[value]:.0f})")
            elif intent == "lowest":
                worst = result.loc[result[value].idxmin()]
                st.success(f"Lowest: {worst[group]} ({worst[value]:.0f})")

            st.dataframe(result)
            st.plotly_chart(px.bar(result, x=group, y=value), key="ask_chart")