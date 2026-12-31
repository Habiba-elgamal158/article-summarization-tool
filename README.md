# Article Summarization Tool

A web app that generates a short summary of an English news article or blog post.

**Live demo:** https://article-summarization-tool-d4yatz3aiz6qubxpapt75h.streamlit.app/

## Screenshots

### Home page
![Home page](screenshots/home.png)

### Summary result
![Summary result](screenshots/summary.png)

### ROUGE evaluation
![ROUGE evaluation](screenshots/rouge.png)

## Features
- Paste text or upload a `.txt` file
- Handles long articles by summarizing them in chunks
- Shows the summary, word counts and the original article
- Warns about very short texts and rejects Arabic text

## Tech stack
Python, PyTorch, Hugging Face Transformers, Streamlit

## Model and data
- Base model: `facebook/bart-large-cnn`
- Dataset: CNN/DailyMail 3.0.0
- Fine-tuning: 1 epoch on 4,608 articles (500 for validation, 500 for testing)

## Results (500 test articles)

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| Original | 0.336 | 0.142 | 0.244 |
| Fine-tuned | 0.340 | 0.141 | 0.239 |

Fine-tuning made no meaningful difference, as the base model was already trained on CNN/DailyMail.
The deployed app uses the original `facebook/bart-large-cnn`.

## Project structure
- `app.py`: Streamlit app
- `ArticleSummarization_Project.ipynb`: data analysis, training and evaluation
- `requirements.txt`: dependencies
- `.streamlit/config.toml`: theme

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
- English only
- Very short texts may produce inaccurate summaries

## Team
- Habiba Elgamal
- Reem Ibrahim
