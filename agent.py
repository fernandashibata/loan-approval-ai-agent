import streamlit as st
import pickle
import pandas as pd

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

# Load the trained decision tree
@st.cache_resource
def load_model():
    with open("my_model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

# Page configuration
st.set_page_config(
    page_title="Loan Routing AI Agent",
    page_icon="🤖",
    layout="wide"
)

st.title("Loan Routing AI Agent")

st.write("BUS 458 | Extra Credit Project")

st.caption("Educational simulation using hypothetical applicant profiles.")

st.divider()

# Compare all three lenders
@tool
def compare_lenders(applicant: dict) -> str:
    """Compare approval probabilities and expected payouts
    across three lenders for a fictional applicant."""

    payouts = {"A": 250, "B": 350, "C": 150}
    results = []

    for lender, payout in payouts.items():

        input_data = pd.DataFrame([applicant])
        input_data["Lender"] = lender

        input_encoded = pd.get_dummies(input_data, dtype=int)

        input_encoded = input_encoded.reindex(
            columns=model.feature_names_in_,
            fill_value=0
        )

        probability = model.predict_proba(input_encoded)[0][1]

        results.append({
            "Lender": lender,
            "Approval Probability": probability,
            "Expected Payout": probability * payout
        })

    return pd.DataFrame(results).to_json(orient="records")

# Test with a fictional applicant
sample_applicant = {
    "Requested_Loan_Amount": 40000,
    "Monthly_Gross_Income": 5000,
    "Monthly_Housing_Payment": 1500,
    "Ever_Bankrupt_or_Foreclose": 0,
    "Reason": "credit_card_refinancing",
    "Fico_Score_group": "excellent",
    "Employment_Status": "full_time",
    "Employment_Sector": "financials"
}

# Connect to Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=st.secrets["GOOGLE_API_KEY"],
    temperature=0
)

# Create the LangChain agent
agent = create_agent(
    model=llm,
    tools=[compare_lenders],
    system_prompt="""
    You are a BUS 458 educational loan routing agent.
    Only evaluate fictional applicant profiles.

    Before calling compare_lenders, collect these fields:

    Requested_Loan_Amount: numeric
    Monthly_Gross_Income: numeric
    Monthly_Housing_Payment: numeric
    Ever_Bankrupt_or_Foreclose: 0 for no, 1 for yes

    Reason: credit_card_refinancing,
    cover_an_unexpected_cost, home_improvement,
    major_purchase, debt_conslidation, other

    Fico_Score_group: excellent, very_good, good, fair, poor

    Employment_Status: full_time, part_time, unemployed

    Employment_Sector: financials, information_technology,
    health_care, industrials, real_estate, utilities,
    materials, energy, consumer_staples,
    communication_services, consumer_discretionary, Unknown

    Use the exact field names and category values above.
    Ask for missing or invalid information.
    Never invent applicant details or model results.

    Compare all three lenders using the tool.
    Explain probabilities and expected payouts.
    Identify the highest simulated expected payout.
    Do not make actual lending decisions.
    """
)

# Chat interface
st.subheader("Chat with the Loan Routing Agent")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display conversation history
for message in st.session_state.messages:
    if message.type in ["human", "ai"] and message.text:
        role = "user" if message.type == "human" else "assistant"
        with st.chat_message(role):
            st.write(message.text)

# Accept user input
if prompt := st.chat_input("Describe a fictional loan applicant..."):

    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing..."):
            try:
                response = agent.invoke({
                    "messages": st.session_state.messages
                    + [{"role": "user", "content": prompt}]
                })

                st.session_state.messages = response["messages"]
                st.write(response["messages"][-1].text)

            except Exception:
                st.error("Unable to complete the request. Please try again.")