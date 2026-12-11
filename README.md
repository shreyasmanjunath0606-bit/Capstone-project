Overview:
This project builds an AI customer-care support system for a Swiggy-style food delivery platform. It combines order data, customer-support tickets, and care policies to support EDA, refund-risk prediction, ticket text classification, retrieval-augmented policy answers, and an agent-style assistant.

Setup:
Prerequisites:
Windows
Python 3.12
Git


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


