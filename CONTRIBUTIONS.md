# Team Contributions

The project work was divided equally among the three team members.

| Member | Email | GitHub username | Main responsibilities |
| --- | --- | --- | --- |
| كيرلس وديع زكي | kokowadea80@gmail.com |  | Data loading, exploratory data analysis, and visualizations (`notebooks/customer_churn.ipynb`, `reports/`) |
| صلاح محمد علي | slahshnawy04@gmail.com | slahshnawy04-collab | Preprocessing, model training, class-imbalance handling, hyperparameter tuning, evaluation, GitHub repository management, and Streamlit deployment (`train.py`, `model/preprocess.py`, GitHub, Streamlit Cloud) |
| أحمد عيد علي سيد | justa7med25@gmail.com |  | Streamlit application, inference, testing, and documentation (`app.py`, `model/predict.py`, `tests/test_inference.py`, `README.md`) |

## How to verify contributions from Git history

```bash
git shortlog -sn --all          # commits per author
git log --author="<name>" --oneline
git log --stat --oneline        # files changed per commit
```

Each member should commit under their own Git name and email so the
history reflects the real split of work.
