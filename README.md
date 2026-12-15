# Contract Review Agent

An AI agent that reviews contracts using Claude. Upload a contract (PDF), and the agent extracts the text, analyzes key clauses, and flags potential risks through a Streamlit interface.

## Tech stack

- **Python 3.12**
- **anthropic** – Claude API client
- **streamlit** – web UI
- **pandas** – tabular results
- **pypdf** – PDF text extraction
- **python-dotenv** – loads environment variables from `.env`

## Setup

```bash
# Create and activate the virtual environment
python3.12 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

Add your Anthropic API key to `.env`:

```
ANTHROPIC_API_KEY=your-key-here
```

`.env` is git-ignored — never commit your key.

## Running

```bash
streamlit run app.py
```

## Data

`data/contracts/` contains 25 sample contracts of varied types (license, supply, services, distribution, franchise, and more), taken from the **Contract Understanding Atticus Dataset (CUAD) v1**.

The full dataset is not committed. To fetch it into `data/raw/` (git-ignored):

```bash
mkdir -p data/raw
curl -L -o data/raw/CUAD_v1.zip https://zenodo.org/api/records/4595826/files/CUAD_v1.zip/content
unzip data/raw/CUAD_v1.zip -d data/raw
```

## Acknowledgments

Contract data comes from [CUAD v1](https://www.atticusprojectai.org/cuad) by [The Atticus Project](https://www.atticusprojectai.org/), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The contracts are unmodified copies of the originals; only the filenames have been changed.

> Dan Hendrycks, Collin Burns, Anya Chen, and Spencer Ball. "CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review." *NeurIPS 2021 Datasets and Benchmarks Track*. [arXiv:2103.06268](https://arxiv.org/abs/2103.06268)
