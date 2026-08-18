# Medical Chatbot for Diagnosis and Doctor Recommendation

Intent classifier plus specialist referral. Training uses scikit-learn (TF-IDF + logistic regression) so it runs on current Python; the architecture matches the résumé pipeline: intent classification, symptom mapping, and context-aware dialogue.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```
