import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="AI Smart Complaint Analyzer",
    page_icon="📢",
    layout="wide"
)

st.title("📢 AI Smart Complaint Analyzer")
st.subheader("Grievance Root-Cause Intelligence System")

# Sample complaint database
if "complaints" not in st.session_state:
    st.session_state.complaints = [
        {"complaint": "Water supply is not available",
         "category": "Water"},
        {"complaint": "Street lights are not working",
         "category": "Electricity"},
        {"complaint": "Road has many potholes",
         "category": "Road"},
        {"complaint": "Garbage is not collected",
         "category": "Sanitation"},
        {"complaint": "No water supply in our area",
         "category": "Water"}
    ]

def analyze_complaint(text):
    text = text.lower()

    categories = {
        "Water": ["water", "tap", "pipeline", "supply"],
        "Electricity": ["electricity", "light", "power", "electric"],
        "Road": ["road", "pothole", "street", "traffic"],
        "Sanitation": ["garbage", "waste", "dirty", "clean"]
    }

    for category, keywords in categories.items():
        if any(word in text for word in keywords):
            return category

    return "General"

def find_root_cause(category):
    causes = {
        "Water": "Possible pipeline leakage or supply disruption.",
        "Electricity": "Possible power supply or maintenance issue.",
        "Road": "Possible poor road maintenance.",
        "Sanitation": "Possible waste collection or management issue.",
        "General": "More information is required to identify the cause."
    }
    return causes[category]

# Complaint input
st.header("Submit Your Complaint")

complaint = st.text_area(
    "Enter your complaint:",
    placeholder="Example: Water supply is not available in my area."
)

if st.button("Analyze Complaint"):
    if complaint.strip():
        category = analyze_complaint(complaint)
        database = st.session_state.complaints

        st.session_state.complaints.append({
            "complaint": complaint,
            "category": category
        })

        st.success("Complaint analyzed successfully!")

        st.write("### Analysis Result")
        st.info(f"Category: {category}")
        st.write("**Possible Root Cause:**")
        st.write(find_root_cause(category))

        # Similar complaint detection
        texts = [item["complaint"] for item in database] + [complaint]

        if len(texts) > 1:
            vectorizer = TfidfVectorizer()
            matrix = vectorizer.fit_transform(texts)
            scores = cosine_similarity(
                matrix[-1], matrix[:-1]
            )[0]

            max_score = max(scores)

            if max_score > 0.25:
                st.warning(
                    "Similar complaint detected! "
                    f"Similarity: {max_score:.0%}"
                )
            else:
                st.success("No strong similar complaint found.")
    else:
        st.error("Please enter a complaint.")

# Dashboard
st.header("📊 Complaint Dashboard")

df = pd.DataFrame(st.session_state.complaints)

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Complaints", len(df))

with col2:
    st.metric("Categories", df["category"].nunique())

st.subheader("Category-wise Complaints")
st.bar_chart(df["category"].value_counts())

st.subheader("All Complaints")
st.dataframe(df, use_container_width=True)
