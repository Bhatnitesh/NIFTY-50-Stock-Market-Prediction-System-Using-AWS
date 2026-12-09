# NIFTY 50 Stock Market Prediction System Using AWS

An academic internship project completed during an internship at the **Airports Authority of India (AAI)**. The project explores how market and company data for NIFTY 50 stocks can be collected, stored in Amazon S3, transformed into technical and fundamental features, analysed with investor-inspired scoring rules, and used to train an XGBoost classifier. A Streamlit dashboard hosted on an Amazon EC2 instance displays prediction results stored in S3.

> **Disclaimer:** This is an educational and experimental machine-learning project. It is not investment advice, does not guarantee returns, and should not be used as the sole basis for trading or investment decisions.

## Table of contents

- [Project overview](#project-overview)
- [Objectives](#objectives)
- [AWS architecture and workflow](#aws-architecture-and-workflow)
- [Technology stack](#technology-stack)
- [Data sources and S3 layout](#data-sources-and-s3-layout)
- [Feature engineering and scoring](#feature-engineering-and-scoring)
- [Machine-learning approach](#machine-learning-approach)
- [Recorded model results](#recorded-model-results)
- [Streamlit dashboard](#streamlit-dashboard)
- [Repository structure](#repository-structure)
- [Setup and execution](#setup-and-execution)
- [AWS deployment notes](#aws-deployment-notes)
- [Security](#security)
- [Limitations and future improvements](#limitations-and-future-improvements)
- [Acknowledgement](#acknowledgement)

## Project overview

The project works with NSE-listed stock symbols included in the notebook's NIFTY 50 symbol list. Historical market prices and selected company financial indicators are retrieved using the `yfinance` Python package. The data is stored in Amazon S3 and processed with Python and pandas.

The notebook creates technical indicators and relative-performance features, calculates a set of investor-inspired scores, and trains an XGBoost binary classifier. The target, `outperform_3m`, is defined by comparing a stock's future 60-trading-day return with the NIFTY index's future 60-trading-day return. The trained model, feature-column list, and test predictions are uploaded to S3.

A separate Streamlit application runs on an Ubuntu Amazon EC2 instance. It reads prediction data from S3 using Boto3 and presents a table, dataset information, and a selectable numerical-column visualisation.

## Objectives

- Collect historical price information for the selected NIFTY 50 constituents and NIFTY index.
- Retrieve selected company financial indicators, including revenue, net income, diluted EPS, total debt, operating cash flow, ROE, book value, and P/E data where available.
- Store raw and processed data and model artefacts in Amazon S3.
- Engineer technical indicators and compare stock performance with the NIFTY index.
- Explore rule-based investor-inspired scoring alongside a supervised XGBoost model.
- Evaluate model predictions on a chronological hold-out test set.
- Display prediction results through a Streamlit dashboard hosted on Amazon EC2.

## AWS architecture and workflow

The implemented workflow is:

1. **Amazon SageMaker notebook environment:** Python notebook development, data preparation, feature engineering, scoring, model training, evaluation, and output generation.
2. **Yahoo Finance through `yfinance`:** Retrieval of historical prices and available company financial-statement data.
3. **Amazon S3:** Central storage for raw market data, company fundamentals, processed feature datasets, trained model files, predictions, and backtest outputs.
4. **XGBoost and scikit-learn:** Training and evaluation of a binary classifier using a chronological training/validation/test split.
5. **Amazon EC2 (Ubuntu):** Hosting the Streamlit dashboard application.
6. **Boto3:** Accessing S3 objects from the notebook and dashboard. On EC2, use an attached IAM instance role rather than embedding access keys in source code.

```text
Yahoo Finance (yfinance)
          |
          v
SageMaker notebook / Python data pipeline
          |
          +---- Historical prices and company fundamentals
          |
          v
Amazon S3 - raw/
          |
          v
Data cleaning and feature engineering
          |
          +---- Technical indicators
          +---- NIFTY-relative performance features
          +---- Investor-inspired scoring features
          |
          v
Amazon S3 - processed/features/
          |
          v
Chronological split -> XGBoost training -> test evaluation
          |
          +---- Model file
          +---- Feature-column file
          +---- Prediction CSV
          |
          v
Amazon S3 - processed/models/ and processed/predictions/
          |
          v
Amazon EC2 (Ubuntu) - Streamlit dashboard
          |
          v
Prediction table, dataset summary and interactive chart
```

The project uses SageMaker for notebook-based development and model experimentation. The materials supplied for this report show the dashboard running directly on EC2; they do not show a deployed SageMaker real-time inference endpoint.

## Technology stack

| Technology | Role in the project |
|---|---|
| Python | Main programming language |
| Amazon SageMaker | Notebook environment for data analysis and model development |
| Amazon S3 | Object storage for raw data, processed features, models, and predictions |
| Amazon EC2 | Ubuntu virtual machine hosting the dashboard |
| Boto3 | Python SDK used to read and write S3 objects |
| yfinance | Retrieval of market and company financial data from Yahoo Finance |
| pandas / NumPy | Data processing, transformations, and feature engineering |
| XGBoost | Binary classification model |
| scikit-learn | Model metrics and evaluation utilities |
| PyArrow | Parquet file support |
| Streamlit | Dashboard interface |
| Plotly | Interactive visualisation support in the dashboard |
| Matplotlib / Seaborn | Model evaluation plots in the notebook |
| Joblib | Saving the trained model and feature-column list |

## Data sources and S3 layout

### Data sources

- Individual NSE stock symbols use the `.NS` suffix in the notebook.
- The NIFTY index is retrieved using the Yahoo Finance symbol `^NSEI`.
- `yfinance` is used to retrieve daily OHLCV price data and available financial-statement fields. Data availability can vary by symbol and over time.

### S3 bucket

The bucket used in the supplied notebook is:

```text
niftyfiftyproject
```

The AWS console screenshots show the **Asia Pacific (Mumbai)** region (`ap-south-1`). Use the region configured for your own AWS resources when running the project.

### Main object-key layout

```text
s3://niftyfiftyproject/
|
+-- raw/
|   +-- market/
|   |   +-- <index-or-symbol>.csv
|   +-- prices/
|   |   +-- <SYMBOL>.NS.csv
|   +-- fundamentals/
|       +-- <SYMBOL>.NS/
|           +-- income_statement.csv
|           +-- balance_sheet.csv
|           +-- cash_flow.csv
|           +-- ROE_Book_value.csv
|           +-- PE.csv
|
+-- processed/
    +-- features/
    |   +-- features.parquet
    |   +-- features_step6.parquet
    +-- models/
    |   +-- xgboost_nifty_outperformance_model.joblib
    |   +-- model_feature_columns.joblib
    +-- predictions/
    |   +-- xgboost_test_predictions.csv
    +-- backtest/
        +-- strategy_comparison.csv
        +-- equity_curves.csv
        +-- drawdowns.csv
```

The notebook writes the listed object keys as part of its processing flow. Some S3 folders visible in the AWS console may be created manually or by other project steps; an S3 folder may also exist without containing an object yet.

## Feature engineering and scoring

The notebook builds a stock-wise historical panel and calculates features including:

- **Returns:** 1-day, 5-day, 20-day, and 60-day returns.
- **Moving averages:** 20-day, 50-day, and 200-day simple moving averages, plus the stock price's distance from each average.
- **Momentum:** 14-period RSI, MACD, MACD signal, and MACD histogram.
- **Risk and volatility:** 20-day return volatility, ATR over 14 periods, and ATR as a percentage of closing price.
- **Volume:** Daily volume change and volume relative to its 20-day average.
- **52-week range:** Distance from the rolling 52-week high and low.
- **Relative performance:** 20-day and 60-day stock returns relative to corresponding NIFTY returns.

The notebook also constructs normalised signals on a 0-to-100 scale and uses them to calculate investor-inspired scores. The score families in the notebook are named after Rakesh Jhunjhunwala, Radhakishan Damani, Raamdeo Agrawal, Vijay Kedia, Porinju Veliyath, Warren Buffett, Peter Lynch, George Soros, Ray Dalio, and Benjamin Graham. The notebook further derives composite and grouped scores, including growth, value, quality, and tactical/momentum groupings.

These are project-defined scoring formulas inspired by broad investment styles. They are not official models, verified replicas of any investor's actual process, or endorsements by the people named.

## Machine-learning approach

### Prediction target

The notebook creates the binary target `outperform_3m` by comparing:

```text
Future stock return = future stock close / current stock close - 1
Future NIFTY return = future NIFTY close / current NIFTY close - 1

outperform_3m = 1, when future stock return > future NIFTY return
outperform_3m = 0, otherwise
```

The future prices are obtained using a 60-trading-day shift. The name `outperform_3m` is therefore an approximate three-month horizon based on trading sessions, not a fixed calendar three-month period.

### Dataset split

The notebook sorts unique observation dates and splits the dataset chronologically:

- 70% of dates for training
- The next 15% of dates for validation
- The final 15% of dates for testing

This preserves temporal order instead of randomly mixing observations from different dates.

### XGBoost configuration

The model is an `XGBClassifier` with the following configuration in the supplied notebook:

| Parameter | Value |
|---|---:|
| `objective` | `binary:logistic` |
| `eval_metric` | `logloss` |
| `n_estimators` | 500 |
| `learning_rate` | 0.03 |
| `max_depth` | 5 |
| `min_child_weight` | 5 |
| `subsample` | 0.80 |
| `colsample_bytree` | 0.80 |
| `reg_alpha` | 0.10 |
| `reg_lambda` | 1.00 |
| `random_state` | 42 |
| Prediction threshold | 0.50 |

The notebook calculates `scale_pos_weight` from the training class counts and evaluates predictions using accuracy, precision, recall, ROC-AUC, a classification report, a confusion matrix, and feature importance.

### Generated artefacts

The notebook saves the trained model and feature-column list locally, generates a test-prediction CSV, and uploads the artefacts to S3:

```text
processed/models/xgboost_nifty_outperformance_model.joblib
processed/models/model_feature_columns.joblib
processed/predictions/xgboost_test_predictions.csv
```

Prediction records include the date, symbol, actual target, predicted probability, predicted class, and a human-readable prediction label.

## Recorded model results

The supplied notebook output records the following hold-out test metrics:

| Metric | Recorded value |
|---|---:|
| Accuracy | 0.4940 (49.40%) |
| Precision | 0.4562 |
| Recall | 0.3274 |
| ROC-AUC | 0.4901 |

The recorded test classification report contains 34,252 observations. The dashboard screenshot from the same project run displays 34,252 rows, 6 columns, and 0 missing values for the prediction data it loaded.

**Interpretation:** The ROC-AUC of 0.4901 is close to 0.50, which is the level associated with chance ranking in a binary classification task. The recorded result does not demonstrate reliable out-of-sample discrimination. Treat the model as an experimental baseline; do not describe it as a proven stock-picking or profitable trading model.

## Streamlit dashboard

The dashboard is titled **NIFTY 50 Machine Learning Dashboard**. The supplied screenshot shows the application:

- Loading prediction data from Amazon S3.
- Displaying a prediction table with fields such as `date`, `symbol`, `outperform_3m`, `predicted_probability`, `predicted_class`, and `prediction_label`.
- Showing dataset information, including row count, column count, and missing-value count.
- Allowing the user to select a numerical column and view a plot over the displayed data index.

The dashboard is hosted on an Ubuntu EC2 instance and is launched on port `8501` in the supplied deployment steps.

## Repository structure

The Windows project-folder screenshot shows `config/`, `dashboard/`, `sql/`, and `src/`, along with `README.md` and `requirements.txt`. A suggested Git repository layout is:

```text
.
├── config/                 # Non-secret project configuration
├── dashboard/
│   └── app.py              # Streamlit dashboard
├── notebooks/
│   └── Stock_Market_Nifty_Fifty_Project.ipynb
├── sql/                    # SQL scripts, if used by the project
├── src/                    # Reusable Python source modules
├── requirements.txt        # Python dependencies
├── .gitignore
└── README.md
```

Keep the actual file names in your repository consistent with the commands below. The notebook uploaded for preparing this README has the original filename spelling `Stock_Martket_Nifty_Fifty_Project`; renaming it to `Stock_Market_Nifty_Fifty_Project.ipynb` is optional and only changes the file name, not the notebook code.

## Setup and execution

### 1. Clone the repository

Replace the placeholder with your GitHub repository URL:

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_FOLDER>
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Ubuntu / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The dashboard dependencies visible in the supplied deployment materials include Streamlit, pandas, Plotly, NumPy, PyArrow, and Boto3. The notebook also uses `yfinance`, `xgboost`, `scikit-learn`, `matplotlib`, `seaborn`, and `joblib`. Make sure every package needed by the files you commit is listed in `requirements.txt`.

### 4. Configure AWS access

The notebook and dashboard access the S3 bucket through Boto3. For local development, configure an AWS profile using the AWS CLI or another approved credential provider:

```bash
aws configure
```

Use credentials with only the permissions required by the project. Do not paste AWS access keys into the notebook, dashboard code, README, or Git repository.

For SageMaker, use the notebook's execution role. For EC2, attach an IAM instance profile/role that grants the application the required S3 read permissions for the prediction objects. The notebook's data-preparation and training steps also need appropriate write permissions to the S3 prefixes they update.

### 5. Run the notebook workflow

Open the notebook in the configured SageMaker notebook environment (or a compatible Jupyter environment with AWS access) and execute its cells in order. The workflow retrieves data, updates S3 objects, prepares features, calculates scores, trains and evaluates the classifier, and uploads model/prediction artefacts.

The notebook depends on external data availability and on the S3 bucket and IAM permissions being configured correctly. Re-running the notebook can generate a different dataset and different evaluation results as source data changes.

### 6. Launch the Streamlit dashboard

From the repository root, run:

```bash
streamlit run dashboard/app.py --server.address 0.0.0.0 --server.port 8501
```

If your dashboard file is named or located differently, update the command to match your repository. Once Streamlit starts, open the EC2 public address with port `8501` from an allowed network:

```text
http://<EC2_PUBLIC_IP>:8501
```

Do not publish an EC2 address in the README unless you specifically intend it to be public and have reviewed the security implications.

## AWS deployment notes

The supplied screenshots show an Ubuntu EC2 instance (instance type `t3.micro`) running the Streamlit application on port `8501`. They also show the project using the Mumbai AWS region (`ap-south-1`). These are details of the captured deployment, not mandatory settings; select resources appropriate to your account and workload.

Before accessing the dashboard remotely:

1. Attach an IAM role to EC2 that allows read access only to the required S3 objects.
2. Configure the EC2 security group to permit inbound TCP port `8501` only from trusted IP addresses or networks.
3. Restrict SSH access to trusted IP addresses and use the approved key-pair process.
4. Keep the Streamlit process running only while required, and stop or terminate unused EC2 resources to control costs.
5. For a production deployment, place the application behind an HTTPS-enabled reverse proxy or suitable managed service rather than exposing the development server directly.

## Security

**Never commit private keys, AWS credentials, passwords, account IDs, or other secrets.** The original project-folder screenshot contains a `.pem` SSH key file. Do not upload that file to GitHub.

A suitable `.gitignore` can include:

```gitignore
# Secrets and SSH keys
*.pem
.env
.env.*
.aws/

# Python environments and caches
.venv/
venv/
__pycache__/
*.py[cod]

# Notebook checkpoints
.ipynb_checkpoints/

# Generated model/data files (include selectively when required)
*.joblib
*.parquet
*.csv
```

If you need to version a small, non-sensitive sample dataset, add a specific exception to `.gitignore` rather than committing live or private data indiscriminately. Keep production data and large model artefacts in S3 or an appropriate model/data registry.

## Limitations and future improvements

- The recorded ROC-AUC is close to 0.50, so further validation and model improvement are needed before predictive usefulness can be claimed.
- Yahoo Finance data availability and historical financial-statement coverage may differ across symbols.
- Corporate actions, survivorship bias, missing data, changes in NIFTY constituents, and point-in-time availability of financial statements should be handled carefully in a research-grade dataset.
- The notebook uses a 60-trading-day relative-performance target, while the strategy backtest section calculates next-day returns for ranked selections. These are different horizons and should be documented and evaluated separately.
- Backtest assumptions such as transaction costs, liquidity, slippage, taxes, rebalancing, and execution prices need more realistic treatment before any real-world interpretation.
- Further work could include walk-forward validation, leakage checks, hyperparameter tuning, calibration, benchmark comparisons, feature stability analysis, and a reproducible data-refresh schedule.
- The EC2 dashboard could be hardened with HTTPS, monitoring, logging, dependency pinning, and automated deployment.

## Acknowledgement

This project was undertaken as part of an internship at the **Airports Authority of India (AAI)**. The report and repository may be updated with the intern's name, department/unit, supervisor details, institution, and internship dates before academic or organisational submission.

---

**Project:** NIFTY 50 Stock Market Prediction System Using AWS  
**Organisation:** Airports Authority of India (AAI)  
**Primary AWS services:** Amazon SageMaker, Amazon S3, and Amazon EC2
