Overview:
This project builds an AI customer-care support system for a Swiggy-style food delivery platform. It combines order data, customer-support tickets, and care policies to support EDA, refund-risk prediction, ticket text classification, retrieval-augmented policy answers, and an agent-style assistant.

Setup:
Prerequisites:
Windows
Python 3.12
Git

## Run the customer care API

From the repository root with your Python environment activated, run

```powershell
python -m pip install -r requirements.txt
python -m uvicorn app:app
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to try the four routes. The first ticket or conversation needs the `all-MiniLM-L6-v2` encoder in the local Hugging Face cache or network access to download it. Use one worker to keep follow-up messages in the same process.

Run `python -m unittest discover -s tests -v` for the test suite. See the [API log and monitoring plan](docs/api_log.md) for sample requests, observed results and limits.


How to reproduce:
mkdir capstone
cd capstone
git init 

mkdir data
cd data
mkdir raw
mkdir processed
cd ..

mkdir docs
touch agent_report.md
touch api_log.md
touch data_audit.md
touch eda_findings.md
touch modelling_report.md
touch rag_report.md
touch text_report.md
cd ..

mkdir models
touch model_registry.md
cd ..

mkdir notebooks

mkdir prompts
cd prompts
touch system_prompts.md
cd ..

mkdir src
cd src
touch agent.py
touch data.py
touch features,py
touch generate_data.py
touch llm.py
touch memory.py
touch predict.py
touch rag.py
touch segments.py
touch texts.py
touch train.py
touch tools.py
cd ..

touch app.py

touch README.md
touch requirements.txt


Part A:
So far, I have set up the project structure and Python environment, generated synthetic food delivery orders, support tickets, and policy documents, and explored the order data. I checked data types, missing values, duplicates, summary statistics, and outliers, then examined correlations with refund requests and compared refund rates across city tiers, payment modes, and weather conditions. I also implemented cleaning steps to remove duplicates, fill missing ratings and ages, convert order dates, and flag high-value orders.

I have worked on feature engineering to capture order timing, delivery delays, value per item, and delivery-distance bands. I encoded membership levels using their intended hierarchy and used one-hot encoding for categorical columns. I documented preprocessing decisions and findings, listed the project’s dependencies, and retained identifiers and the refund target for later use. Model training and evaluation are the next stage, with scaling deferred until the training data is separated from the test data.

