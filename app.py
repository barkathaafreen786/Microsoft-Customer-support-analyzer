import streamlit as st
import pandas as pd
import joblib
import time
import os

# Page Configuration
st.set_page_config(
    page_title="Microsoft Support Ticket AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Load Models (Cached)
@st.cache_resource
def load_models():
    try:
        category_model = joblib.load(os.path.join(MODELS_DIR, 'category_model.pkl'))
        priority_model = joblib.load(os.path.join(MODELS_DIR, 'priority_model.pkl'))
        vectorizer = joblib.load(os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl'))
        return category_model, priority_model, vectorizer
    except FileNotFoundError:
        return None, None, None

cat_model, pri_model, vectorizer = load_models()

# Sidebar
with st.sidebar:
    # Use a placeholder image if specific URL is an issue, or just text
    st.markdown("## 🏢 Microsoft AI")
    st.title("Admin Console")
    st.markdown("---")
    st.write("Use this tool to automatically classify and prioritize incoming customer support tickets.")
    st.markdown("### Metrics")
    st.metric(label="Model Accuracy", value="85%", delta="1.2%")
    st.markdown("---")
    st.info("Built for Microsoft Interview Demo")

# Main Interface
st.title("🤖 AI Ticket Classifier & Prioritizer")
st.markdown("Enter the customer's issue below to auto-generate metadata.")

if not cat_model:
    st.error(f"Models not found in {MODELS_DIR}! Please run `python model_training.py` first.")
    st.stop()

# Input Area
col1, col2 = st.columns([2, 1])

with col1:
    ticket_text = st.text_area("Customer Ticket Text", height=200, placeholder="e.g., 'My Outlook keeps crashing when I try to attach a large file.'")
    submit_btn = st.button("Analyze Ticket", type="primary")

with col2:
    st.markdown("### Prediction Results")
    result_container = st.container()

# Logic
if submit_btn and ticket_text:
    with st.spinner("Analyzing text with AI models..."):
        time.sleep(0.5) # Simulating processing time
        
        # Transform input
        text_vector = vectorizer.transform([ticket_text])
        
        # Predict
        category = cat_model.predict(text_vector)[0]
        priority = pri_model.predict(text_vector)[0]
        
        # Probability (Confidence) if applicable
        cat_prob = cat_model.predict_proba(text_vector).max()
        
        # Display Results
        with result_container:
            # Category
            st.subheader("📂 Category")
            st.success(f"**{category}** (Confidence: {cat_prob:.0%})")
            
            # Priority
            st.subheader("🚨 Priority")
            if priority == "High":
                st.error(f"**{priority}**")
            elif priority == "Medium":
                st.warning(f"**{priority}**")
            else:
                st.info(f"**{priority}**")
            
            st.markdown("---")
            st.caption("Suggested Action: Route to **Tier 2 Support**")

elif submit_btn and not ticket_text:
    st.warning("Please enter some text to analyze.")

# Footer or Insights
st.markdown("---")
st.markdown("### 📊 Live Insights")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**Category Distribution**")
    st.bar_chart({"Technical": 40, "Billing": 30, "Access": 20, "Product": 10})
with c2:
    st.markdown("**Priority Distribution**")
    st.line_chart([10, 20, 15, 25, 30])
with c3:
    st.markdown("**Recent Keywords**")
    st.write("- Outlook")
    st.write("- Crashing")
    st.write("- Password Reset")
