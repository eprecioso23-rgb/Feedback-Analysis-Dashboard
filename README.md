# Pasigarbo sa ADSSU – Streamlit Dashboard

A Streamlit application starter for the Pasigarbo sa ADSSU Participant Experience and Satisfaction Analysis.

## Run locally
1. Install Python 3.10 or newer.
2. Download or clone this repository.
3. Open a terminal in the project folder.
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Run:
   ```bash
   streamlit run app.py
   ```
6. Upload an anonymized Excel (`.xlsx`) or CSV survey export using the sidebar.

## Deploy with GitHub and Streamlit Community Cloud
1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, and `README.md`.
3. Open Streamlit Community Cloud and connect your GitHub account.
4. Choose the repository and branch.
5. Set the main file path to `app.py` and deploy.

## Included pages
- Overview
- Satisfaction Analysis
- K-Means Clustering
- Data Preview

## Important data and research notes
- This app reads the file uploaded in the sidebar; it is not automatically connected to Google Forms.
- The app tries to identify numeric 1–5 rating columns. Check the selected fields before interpreting results.
- K-Means requires complete numeric rating values for the selected features.
- Small datasets are flagged as exploratory. The current 14-response preliminary sample should not be used to claim stable clusters.
- Never commit raw participant data, names, emails, student numbers, or other personal information to a public GitHub repository.
- Obtain adviser/institution approval and follow applicable research ethics and privacy requirements.
