
import streamlit as st
import joblib
import re

# Load models
@st.cache_resource
def load_models():
    model = joblib.load('language_model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    return model, vectorizer

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    text = ' '.join(text.split())
    return text

def predict_language(text, model, vectorizer):
    cleaned = preprocess_text(text)
    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    return prediction

# Streamlit UI
st.set_page_config(page_title="Kenyan Language Identifier", page_icon="🌍")
st.title("🌍 Kenyan Language Identifier")
st.markdown("Identify **Swahili**, **English**, **Sheng**, **Luo**, or **Kikuyu** text")

st.markdown("---")

# Text input
user_input = st.text_area("Enter your text here:", height=100)

# Language color mapping
colors = {
    "Swahili": "🟢", "English": "🔵", "Sheng": "🟠", 
    "Luo": "🟣", "Kikuyu": "🔴"
}

if st.button("🔍 Identify Language", type="primary"):
    if user_input.strip():
        model, vectorizer = load_models()
        prediction = predict_language(user_input, model, vectorizer)
        emoji = colors.get(prediction, "🌐")
        st.success(f"{emoji} **Predicted Language: {prediction}**")
    else:
        st.warning("Please enter some text!")

# Examples
st.markdown("---")
st.markdown("### Try these examples:")
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("Swahili: Niko sokoni"):
        st.session_state.user_input = "Niko sokoni"
with col2:
    if st.button("English: I love programming"):
        st.session_state.user_input = "I love programming"
with col3:
    if st.button("Sheng: Wacha tuende base"):
        st.session_state.user_input = "Wacha tuende base"

# Sidebar
with st.sidebar:
    st.markdown("## Supported Languages")
    st.markdown("""
    - 🟢 **Swahili**
    - 🔵 **English**
    - 🟠 **Sheng** (Urban Kenyan slang)
    - 🟣 **Luo**
    - 🔴 **Kikuyu**
    """)
    st.markdown("---")
    st.markdown("Built with Streamlit & scikit-learn")
