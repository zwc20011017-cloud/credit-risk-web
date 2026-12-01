# Credit Risk Predictor

Streamlit demonstration of the supplied personal-credit risk model. It loads the
saved Gradient Boosting pipeline and displays model comparison and data charts.

## Deploy on Streamlit Community Cloud

1. Upload the contents of this folder to the root of a GitHub repository. Keep the
   `model/` and `charts/` subdirectories. The repository can remain private.
2. Sign in at https://share.streamlit.io and connect that GitHub account.
3. Choose **Create app**, select the repository and branch, and use **app.py** as
   the main file path.
4. Under **Advanced settings**, select **Python 3.12**, then deploy.
5. To let others open the app without an invitation, set app sharing to public
   after deployment. A private source repository can still serve a public app.

Official deployment instructions:
https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

Sharing instructions:
https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app

## Local execution

Use Python 3.12 in a virtual environment:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Dependencies are pinned to the locally verified app environment. In particular,
the saved model requires scikit-learn 1.9.1. The app does not retrain on startup.
The original benchmark CSV and training notebooks are not required for this app.

## Data and interpretation

Benchmark source:
https://www.kaggle.com/datasets/adilshamim8/credit-risk-benchmark-dataset

The supplied study uses a balanced benchmark sample. Outputs describe the model's
predictions in that setting and should not be interpreted as validated production
lending probabilities. The displayed model metrics reproduce the supplied study;
hosting the app does not constitute a new independent validation.
