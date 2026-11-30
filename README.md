# 🛡️ Spam Shield AI — Streamlit Edition

Spam detection web app powered by **Streamlit + Scikit-learn (TF-IDF + Multinomial Naive Bayes)**, structured with a flat root layout for one-click deployment on **Streamlit Community Cloud**.

## Project Structure
```
spam_detection_streamlit/
├── streamlit_app.py        # Main Streamlit web app
├── train_model.py          # Dataset builder & Naive Bayes training script
├── requirements.txt        # Python dependencies for Streamlit Cloud
├── .streamlit/
│   └── config.toml         # Dark theme configuration
├── data/
│   └── spam.csv            # Generated training dataset
└── model/
    ├── model.pkl           # Trained MultinomialNB classifier
    ├── vectorizer.pkl      # Fitted TfidfVectorizer
    └── metrics.pkl         # Evaluation metrics (Accuracy, Precision, Recall, F1)
```

## Run Locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud (Free)
1. Push all files inside `spam_detection_streamlit/` to a **GitHub repository** (ensure `streamlit_app.py` and `requirements.txt` are in the root of the repo, not inside a nested subfolder).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app**, select your repository and branch, and set **Main file path** to `streamlit_app.py`.
4. Click **Deploy!**
