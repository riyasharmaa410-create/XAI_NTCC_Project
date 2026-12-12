# Explainable AI (XAI): Making AI Transparent

A Streamlit web app that trains a Random Forest on the Breast Cancer Wisconsin (Diagnostic) dataset and explains every prediction, so a user can see which features drove the model's decision instead of getting a bare label.

Live demo: https://xai-ntcc-project.streamlit.app/

The demo runs on Streamlit Community Cloud's free tier, so it sleeps after about 12 hours without visitors. If you land on the sleep screen, click "get this app back up" and it starts in under a minute.

What it does: it runs the full ML pipeline in the browser, from dataset upload and preprocessing through Random Forest training, evaluation and per-prediction explanations. The model is a Random Forest with 200 trees trained on Breast Cancer Wisconsin (569 records, 30 features). Predictions are explained with perturbation-based local feature contributions, so changing one feature shows how the prediction moves, and global impurity-based feature importance covers the whole model. Any uploaded tabular dataset can be preprocessed and trained the same way.

Results on the held-out test set: 96.49% accuracy, 100.00% precision, 90.48% recall, 95.00% F1, benchmarked against Logistic Regression.

Tech stack: Python, Streamlit, scikit-learn, Pandas, NumPy.

![App screenshot](app-preview.png)

Built as an NTCC project at Amity University Jharkhand (Aug-Oct 2026), with a weekly log and a written report.
