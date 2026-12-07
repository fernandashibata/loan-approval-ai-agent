
import streamlit as st
import pickle
import pandas as pd
import json
import math
import html
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI


# Page configuration
st.set_page_config(
    page_title="Loan Approval",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Load trained model
@st.cache_resource
def load_model():
    with open(Path(__file__).parent / "my_model.pkl", "rb") as file:
        return pickle.load(file)


model = load_model()


# Applicant fields
fields = {
    "Requested_Loan_Amount": "Loan amount",
    "Reason": "Loan purpose",
    "Monthly_Gross_Income": "Monthly income",
    "Employment_Status": "Employment status",
    "Employment_Sector": "Employment sector",
    "Fico_Score_group": "Credit score group",
    "Monthly_Housing_Payment": "Housing payment",
    "Ever_Bankrupt_or_Foreclose": "Bankruptcy history"
}

categories = {
    "Reason": [
        "credit_card_refinancing",
        "cover_an_unexpected_cost",
        "home_improvement",
        "major_purchase",
        "debt_conslidation",
        "other"
    ],
    "Employment_Status": [
        "full_time", "part_time", "unemployed"
    ],
    "Employment_Sector": [
        "financials",
        "information_technology",
        "health_care",
        "industrials",
        "real_estate",
        "utilities",
        "materials",
        "energy",
        "consumer_staples",
        "communication_services",
        "consumer_discretionary",
        "Unknown"
    ],
    "Fico_Score_group": [
        "excellent", "very_good", "good", "fair", "poor"
    ]
}

money_fields = {
    "Requested_Loan_Amount": 125000,
    "Monthly_Gross_Income": 15000,
    "Monthly_Housing_Payment": 3300
}

payouts = {"A": 250, "B": 350, "C": 150}

welcome = (
    "Hi! Let's start with your fictional applicant. "
    "How much would they like to borrow?"
)

example_prompt = (
    "A fictional applicant is requesting a $40,000 loan "
    "for credit card refinancing. They work full-time "
    "in financial services, earn $5,000 monthly, "
    "have excellent credit, pay $1,500 monthly for housing, "
    "and have never declared bankruptcy or experienced foreclosure."
)


# Conversation and applicant memory
if "profile" not in st.session_state:
    st.session_state.profile = {}

if "messages" not in st.session_state:
    st.session_state.messages = []


# Capture the profile outside the LangChain tools
# to avoid Streamlit threading errors.
applicant_profile = st.session_state.profile


def reset_application():
    applicant_profile.clear()
    st.session_state.messages = []


# Tool 1: Collect and validate applicant information
@tool
def update_profile(details: dict) -> str:
    """Store explicitly supplied fictional applicant details
    using the exact dataset field names and categories."""

    errors = []

    for key, value in details.items():

        if key not in fields:
            errors.append(f"Unknown field: {key}")
            continue

        if key in money_fields:
            try:
                if isinstance(value, bool):
                    raise ValueError

                value = float(value)

                if not math.isfinite(value) or not 0 <= value <= money_fields[key]:
                    raise ValueError

                if key == "Requested_Loan_Amount" and value == 0:
                    raise ValueError

            except (ValueError, TypeError, OverflowError):
                errors.append(
                    f"Invalid amount for {key}; "
                    f"maximum is {money_fields[key]}."
                )
                applicant_profile.pop(key, None)
                continue

        elif key in categories:

            if value not in categories[key]:
                errors.append(f"Invalid category for {key}.")
                applicant_profile.pop(key, None)
                continue

        elif key == "Ever_Bankrupt_or_Foreclose":

            if value not in [0, 1]:
                errors.append("Bankruptcy history must be 0 or 1.")
                applicant_profile.pop(key, None)
                continue

            value = int(value)

        applicant_profile[key] = value

    missing = [
        key for key in fields
        if key not in applicant_profile
    ]

    return json.dumps({
        "profile": applicant_profile,
        "missing": missing,
        "errors": errors
    })


# Tool 2: Compare all three lenders
@tool
def compare_lenders() -> str:
    """Calculate simulated approval probabilities and expected
    payouts for the completed fictional applicant profile."""

    applicant = dict(applicant_profile)

    missing = [
        key for key in fields
        if key not in applicant
    ]

    if missing:
        return json.dumps({
            "error": "Applicant profile is incomplete",
            "missing": missing
        })

    results = []

    for lender, payout in payouts.items():

        input_data = pd.DataFrame([applicant])
        input_data["Lender"] = lender

        input_encoded = pd.get_dummies(
            input_data,
            dtype=int
        )

        input_encoded = input_encoded.reindex(
            columns=model.feature_names_in_,
            fill_value=0
        )

        probability = float(
            model.predict_proba(input_encoded)[0][1]
        )

        results.append({
            "Lender": lender,
            "Approval Probability": probability,
            "Expected Payout": round(probability * payout, 2)
        })

    return json.dumps(results)


# Connect Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=st.secrets["GOOGLE_API_KEY"],
    temperature=0
)


# Create LangChain agent
agent = create_agent(
    model=llm,
    tools=[update_profile, compare_lenders],
    system_prompt=f"""
    You are a conversational loan analysis agent for
    an educational BUS 458 project.

    Use fictional applicants only.
    Never request personally identifying information.
    Do not make actual lending decisions or give
    personal financial advice.

    Required fields:
    {json.dumps(fields)}

    Allowed categories:
    {json.dumps(categories)}

    Numeric maximums:
    {json.dumps(money_fields)}

    Loan amount must be positive.
    Income and housing payment must be nonnegative.
    Ever_Bankrupt_or_Foreclose is 0 for no and 1 for yes.

    At the start of this turn, the stored profile is:
    {json.dumps(applicant_profile)}

    The opening question shown to the user is:
    {welcome}

    Whenever the user provides or corrects applicant
    details, call update_profile first.

    Use exact dataset field names and category values
    in tools, but everyday language in chat.

    Never guess missing information.

    Ask one missing question at a time.
    Offer choices for categorical questions.

    Use tool feedback to correct invalid or missing
    information.

    Do not call compare_lenders in the same tool-call
    batch as update_profile.

    After all eight fields have been collected and
    validated, call compare_lenders.

    Present results in a concise Markdown table with:
    Lender, Approval Probability, and Expected Payout.

    Display probabilities as percentages and payouts
    in dollars.

    Explain the highest simulated expected payout,
    noting that it is a model estimate, not a
    guaranteed outcome.

    Never invent model results.

    Do not treat simulations as actual lending
    recommendations.

    If the user wants to discuss a different applicant,
    direct them to Start new application.
    """
)


# Custom appearance
st.markdown("""
<style>

.block-container {
    max-width: 1300px;
    padding-top: 3rem;
    padding-bottom: 2rem;
}

h1 {
    font-size: 3rem !important;
    letter-spacing: -1px;
}

[data-testid="stSidebar"] {
    min-width: 340px;
}

.profile-card {
    border: 1px solid #DDD8CA;
    border-radius: 14px;
    padding: 10px 16px;
    background: #FAF8F1;
    margin: 6px 0 10px;
}

.profile-row {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 5px 0;
}

.profile-label {
    color: #716C60;
    font-size: 14px;
}

.profile-value {
    color: #302E26;
    font-size: 16px;
    font-weight: 500;
}

.pending {
    color: #817967;
    font-size: 14px;
}

.lender-row {
    display: flex;
    justify-content: space-between;
    padding: 7px 0;
    font-size: 15px;
    border-bottom: 1px solid #DDD8CA;
}

.stButton button {
    border-radius: 9px;
}

[data-testid="stChatMessage"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# Main heading
st.title("Loan Approval")

st.caption("Fernanda Shibata · BUS 458")

st.write(
    "Explore how a fictional loan application "
    "performs across three lenders."
)


# Sidebar controls
with st.sidebar:

    st.markdown("### Applicant profile")

    if st.button(
        "Start new application",
        use_container_width=True
    ):
        reset_application()
        st.rerun()

    profile_area = st.container()

    st.markdown("#### Lender bounties")

    st.html("""
    <div class="lender-row">
        <span>Lender A</span>
        <strong>$250</strong>
    </div>

    <div class="lender-row">
        <span>Lender B</span>
        <strong>$350</strong>
    </div>

    <div class="lender-row">
        <span>Lender C</span>
        <strong>$150</strong>
    </div>
    """)

    st.caption(
        "Expected payout = probability × bounty"
    )

    st.caption(
        "Educational simulation. Fictional applicants only."
    )


# Sample applicant button
example_clicked = st.button(
    "Try a sample applicant",
    type="tertiary"
)

if example_clicked:
    reset_application()

st.divider()


# Welcome message
with st.chat_message(
    "assistant",
    avatar=":material/chat_bubble:"
):
    st.write(welcome)


# Display conversation history
for message in st.session_state.messages:

    if message.type in ["human", "ai"] and message.text:

        role = (
            "user" if message.type == "human"
            else "assistant"
        )

        avatar = (
            ":material/person:"
            if role == "user"
            else ":material/chat_bubble:"
        )

        with st.chat_message(role, avatar=avatar):
            st.write(message.text)


# Chat input
user_input = st.chat_input(
    "Tell me about your fictional applicant..."
)

prompt = (
    example_prompt if example_clicked
    else user_input
)


# Run agent
if prompt:

    with st.chat_message(
        "user",
        avatar=":material/person:"
    ):
        st.write(prompt)

    with st.chat_message(
        "assistant",
        avatar=":material/chat_bubble:"
    ):

        with st.spinner("Analyzing..."):

            previous_profile = dict(applicant_profile)

            try:

                response = agent.invoke(
                    {
                        "messages": st.session_state.messages
                        + [
                            {
                                "role": "user",
                                "content": prompt
                            }
                        ]
                    },
                    config={
                        "recursion_limit": 16,
                        "max_concurrency": 1
                    }
                )

                st.session_state.messages = response["messages"]

                st.write(
                    response["messages"][-1].text
                )

            except Exception as error:

                applicant_profile.clear()
                applicant_profile.update(previous_profile)

                print(
                    f"Agent request failed: {type(error).__name__}"
                )

                st.error(
                    "Unable to complete the request. "
                    "Please try again."
                )


# Format collected values
def format_value(key, value):

    if key in money_fields:
        return f"${value:,.0f}"

    if key == "Ever_Bankrupt_or_Foreclose":
        return "Yes" if value == 1 else "No"

    if value == "debt_conslidation":
        return "Debt consolidation"

    return str(value).replace("_", " ").capitalize()


# Live applicant profile
with profile_area:

    completed = len(applicant_profile)

    st.caption(
        f"{completed} of 8 details collected"
    )

    st.progress(completed / 8)

    profile_html = '<div class="profile-card">'

    for key, label in fields.items():

        if key in applicant_profile:

            symbol = "✓"
            color = "#658269"

            value = html.escape(
                format_value(key, applicant_profile[key])
            )

            value_class = "profile-value"

        else:

            symbol = "○"
            color = "#B0AA9B"
            value = "Not entered"
            value_class = "pending"

        profile_html += f"""
        <div class="profile-row">

            <span style="color:{color};font-size:16px;">
                {symbol}
            </span>

            <div>
                <div class="profile-label">{label}</div>
                <div class="{value_class}">{value}</div>
            </div>

        </div>
        """

    profile_html += "</div>"

    st.html(profile_html)
