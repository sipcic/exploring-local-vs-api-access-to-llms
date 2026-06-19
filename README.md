# Exploring Local vs API Access to Large Language Models

## Overview

This project compares three approaches for leveraging Large Language Models (LLMs):

1. Local Model Deployment
2. API-Based Model Access
3. Retrieval-Augmented Generation (RAG)

The primary objective is to demonstrate how Retrieval-Augmented Generation (RAG) can help organizations leverage powerful foundation models while maintaining control over proprietary data, reducing the risk of sensitive information leakage, and improving response relevance through enterprise-specific context.

Using an IT ticket-resolution use case, the project demonstrates how enterprise knowledge can be stored in a vector database, retrieved at runtime, and supplied to an LLM as contextual information to improve response relevance without retraining the underlying model.

The primary project artifact is:

```text
notebook/Exploring_Local_vs_API_vs_RAG.ipynb
```

The notebook contains architecture discussions, executable examples, implementation walkthroughs, analysis, and recommendations. It serves as both the technical paper and the hands-on implementation guide for the project.

## Key Findings

| Dimension | Local Deployment | API Access | RAG |
|------------|-----------------|------------|-----|
| Data Control | High | Lower | High |
| Infrastructure Complexity | High | Low | Medium |
| Knowledge Updates | Retraining Required | Provider Controlled | Dynamic Retrieval |
| Response Relevance | Model Dependent | Model Dependent | Enterprise Context Aware |
| Proprietary Data Protection | High | Lower | High |
| Operational Cost | High | Low | Medium |

For many enterprise use cases, RAG provides the most balanced approach by combining enterprise data control, dynamic knowledge retrieval, and context-aware responses while avoiding both the infrastructure burden of local deployment and the data governance challenges associated with direct API access.


## Repository Structure

```text
exploring-local-vs-api-access-to-llms/
│
├── README.md
├── .gitignore
│
├── notebook/
│   └── Exploring_Local_vs_API_vs_RAG.ipynb
│
├── code/
│   ├── llm_api.py
│   ├── vector_db_build.py
│   ├── ticket_api.py
│   ├── tickets.json
│   └── requirements.txt
│
├── images/
│   └── ...
│
└── docs/
    └── Exploring_Local_vs_API_vs_RAG.pdf
```


## Prerequisites

- Python 3.11+
- Jupyter Notebook or JupyterLab
- OpenAI API Key
- Internet access


## Clone the Repository

```bash
git clone https://github.com/sipcic/exploring-local-vs-api-access-to-llms.git

cd exploring-local-vs-api-access-to-llms
```


## Create a Virtual Environment

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
```

## Install Dependencies

```bash
pip install --upgrade pip
pip install -r code/requirements.txt
```

## Configure OpenAI API Key

Set the environment variable:

**macOS / Linux**

```bash
export OPENAI_API_KEY="your-api-key"
```

**Windows PowerShell**
```PowerShell
$env:OPENAI_API_KEY="your-api-key"
```

Verify:

**macOS / Linux**
```bash
echo $OPENAI_API_KEY
```

**Windows PowerShell**
```PowerShell
echo $env:OPENAI_API_KEY
```

## Launch Jupyter

```bash
jupyter notebook
```

or

```bash
jupyter lab
```

Open:

```text
notebook/Exploring_Local_vs_API_vs_RAG.ipynb
```

## Running the Project

All implementation, architecture explanations, execution steps, analysis, and recommendations are documented inside the notebook.

Follow the notebook sequentially:

1. Local Model Deployment
2. API Access
3. Retrieval-Augmented Generation (RAG)
4. Comparison Matrix
5. Recommendations

## Supporting Source Code

### API Access Service

```text
code/llm_api.py
```
Provides a REST API wrapper around a hosted OpenAI model and supports the API Access section of the notebook.

### Vector Database Builder

```text
code/vector_db_build.py
```

Builds the FAISS vector database from historical tickets.

### RAG API

```text
code/ticket_api.py
```

Provides the FastAPI service used by the notebook RAG examples.

### Sample Data

```text
code/tickets.json
```

Contains sample ticket data used to build the vector database.

## Recommended .gitignore

```text
.venv/
__pycache__/
*.pyc
.ipynb_checkpoints/

ticket_index.faiss
ticket_mapping.json
```

## Troubleshooting

### Package Installation Issues

```bash
pip install --upgrade pip
pip install -r code/requirements.txt
```

### OpenAI Authentication Errors

Verify the environment variable is configured.

**macOS / Linux**

```bash
echo $OPENAI_API_KEY
```

**Windows PowerShell**

```powershell
echo $env:OPENAI_API_KEY
```

If no value is returned, configure the environment variable and restart the terminal or Jupyter session.

> **Note**
>
> If you configure `OPENAI_API_KEY` after starting Jupyter Notebook, restart the notebook kernel or relaunch Jupyter so the new environment variable becomes available to Python.

### Jupyter Not Found

```bash
pip install jupyter
```

## License

This repository is provided for educational, research, and demonstration purposes. All code and examples should be reviewed and adapted before use in production environments.
