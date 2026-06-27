# BBC Urdu N-gram Text Generator

Statistical **N-gram language models** (Unigram, Bigram, Trigram with Laplace smoothing)
trained on a scraped corpus of BBC Urdu news articles, served through an interactive
right-to-left **Streamlit** web app that generates Urdu headlines and article text.

## Highlights

- From-scratch Unigram / Bigram / Trigram models in pure Python (`models.py`) with
  add-one (Laplace) smoothing and probability-weighted sampling.
- Trained on a corpus of scraped BBC Urdu articles (tokenized + stemmed), with
  **perplexity** comparison across model orders for evaluation.
- Streamlit dashboard (`dashboard.py`) with full RTL Urdu rendering, adjustable
  generation length, and model selection.

## Setup

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

The app expects a trained `urdu_ngram_models.pkl` (the serialized Unigram/Bigram/Trigram
models). Train it on your own tokenized corpus, or load your pickle into the working
directory. Large corpora, pickles, and generated artifacts are git-ignored.

## Tech

Python, Streamlit, NLTK-style tokenization, pickle. Models implemented from scratch
(no ML framework).
