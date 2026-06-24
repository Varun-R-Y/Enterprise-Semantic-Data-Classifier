import streamlit as st
import pandas as pd
import time
import re
from classifier_core import process_columns

# Must be the first Streamlit command
st.set_page_config(
    page_title="Semantic Column Classifier",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
    <style>
    .main {
        background-color: #0E1117;
    }
    .st-emotion-cache-1wivap2 {
        padding: 2rem 1.5rem;
    }
    .big-font {
        font-size:20px !important;
        font-weight: 500;
        color: #E0E0E0;
    }
    .industry-badge {
        display: inline-block;
        padding: 0.5em 1.5em;
        font-size: 1.5rem;
        font-weight: 700;
        color: #ffffff;
        background: linear-gradient(135deg, #6B73FF 0%, #000DFF 100%);
        border-radius: 8px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .unknown-badge {
        background: linear-gradient(135deg, #FF6B6B 0%, #FF000D 100%);
    }
    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🧠 Industry-Aware Column Classification")
st.markdown("<p class='big-font'>Transform raw data headers into standardized semantic features and auto-detect the industry domain.</p>", unsafe_allow_html=True)
st.divider()

def display_results(raw_columns):
    if not raw_columns:
        st.warning("No columns to process. Please provide valid input.")
        return
        
    with st.spinner("Analyzing semantic similarity with SBERT..."):
        # Add a slight artificial delay to make it feel like "heavy processing" if it's too fast
        time.sleep(0.5)
        industry, mappings, scores = process_columns(raw_columns)
    
    st.subheader("🎯 Classification Results")
    
    # Industry Badge
    if industry == "Unknown":
        st.markdown(f'<div class="industry-badge unknown-badge">Detected Industry: {industry}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="industry-badge">Detected Industry: {industry}</div>', unsafe_allow_html=True)
        
    st.markdown("### 📊 Column Mapping")
    
    # Format as a clean DataFrame
    df_mappings = pd.DataFrame(mappings, columns=["Raw Column (Input)", "Standardized Semantic Column"])
    st.dataframe(df_mappings, width="stretch", hide_index=True)
    
    with st.expander("Show Industry Scores Details"):
        st.json(scores)

# Tabs for Input Options
tab1, tab2 = st.tabs(["✍️ Manual Input", "📂 CSV Upload"])

with tab1:
    st.markdown("### Enter Column Names")
    st.caption("Provide comma-separated raw column names (e.g., `cust_id, txn_amt, acc_bal`)")
    
    manual_input = st.text_area("Raw Columns", height=100, placeholder="cust_id, acc_bal, txn_amt, location, age")
    
    if st.button("Classify Manual Input", type="primary", width="stretch"):
        if manual_input.strip():
            # Clean and split the input by comma or newline
            raw_cols = [col.strip() for col in re.split(r'[,\n]+', manual_input) if col.strip()]
            display_results(raw_cols)
        else:
            st.error("Please enter some column names.")

with tab2:
    st.markdown("### Upload Dataset")
    st.caption("Upload a CSV file. The system will extract the header row automatically.")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    
    if uploaded_file is not None:
        try:
            # Read only the first row (header) to save memory, auto-detect separator
            df = pd.read_csv(uploaded_file, nrows=0, sep=None, engine='python')
            raw_cols = list(df.columns)
            
            st.success(f"Successfully extracted {len(raw_cols)} columns from the file.")
            
            if st.button("Classify CSV Columns", type="primary", width="stretch"):
                display_results(raw_cols)
                
        except Exception as e:
            st.error(f"Error reading the file: {e}")
