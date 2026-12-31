import re
import streamlit as st
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "sshleifer/distilbart-cnn-12-6"
CHUNK_TOKENS = 900
MIN_WORDS = 50

@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return tokenizer, model.to(device).eval(), device

def split_into_chunks(text, tokenizer):
    """Group whole sentences into chunks that fit the model."""
    chunks, current, size = [], [], 0
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        length = len(tokenizer.encode(sentence, add_special_tokens=False))
        if current and size + length > CHUNK_TOKENS:
            chunks.append(" ".join(current))
            current, size = [], 0
        current.append(sentence)
        size += length
    if current:
        chunks.append(" ".join(current))
    return chunks

def summarize(text, tokenizer, model, device):
    inputs = tokenizer(text, max_length=1024, truncation=True, return_tensors="pt").to(device)
    n = inputs["input_ids"].shape[1]
    with torch.no_grad():
        ids = model.generate(
            **inputs,
            max_length=min(142, max(30, n)),
            min_length=min(40, n // 3),  
            num_beams=4,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    return tokenizer.decode(ids[0], skip_special_tokens=True).replace(" .", ".").strip()

st.set_page_config(page_title="Article Summarizer")
st.markdown("""
<style>
.stApp { background: linear-gradient(180deg, #EDE7FB 0%, #F8F6FD 100%); }
[data-testid="stHeader"] { background: transparent; }
.block-container {
    background: #FFFFFF;
    max-width: 760px;
    margin-top: 3rem;
    margin-bottom: 3rem;
    padding: 2.5rem;
    border-radius: 20px;
    box-shadow: 0 10px 40px rgba(91, 63, 160, 0.12);
}
h1 { color: #4C2A92; text-align: center; }
.subtitle { text-align: center; color: #6E6485; margin-bottom: 1.5rem; }
[data-testid="stFileUploaderDropzone"], textarea {
    background: #F7F4FE !important;
}
.stButton > button {
    width: 100%;
    background: #6D4AC4;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.7rem;
}
.stButton > button:hover { background: #5B3BAA; color: white; }
</style>
""", unsafe_allow_html=True)

st.title("Article Summarizer")
st.markdown('<p class="subtitle">Paste an English article or upload a .txt file.</p>',
            unsafe_allow_html=True)

uploaded = st.file_uploader("Upload a text file", type=["txt"])
typed = st.text_area("Or paste the article here", height=250)

if st.button("Summarize"):
    try:
        article = uploaded.getvalue().decode("utf-8") if uploaded else typed
        article = article.strip()
        words = len(article.split())

        if not article:
            st.error("Add an article first.")
        elif re.search(r"[\u0600-\u06FF]", article):
            st.error("This model only summarizes English text.")
        else:
            if words < MIN_WORDS:
                st.warning("This text is very short, so the summary may be inaccurate.")
            tokenizer, model, device = load_model()
            with st.spinner("Summarizing..."):
                chunks = split_into_chunks(article, tokenizer)
                summary = " ".join(summarize(c, tokenizer, model, device) for c in chunks)

            st.subheader("Summary")
            st.write(summary)
            st.caption(f"Article: {words} words. Summary: {len(summary.split())} words.")
            with st.expander("Original article"):
                st.write(article)
    except UnicodeDecodeError:
        st.error("Couldn't read the file. Save it as UTF-8 text and try again.")
    except Exception as e:
        st.error(f"Summarization failed: {e}")
