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

To extract clauses from a single contract as JSON:

```bash
python -m src.extractor data/contracts/05_supply__MEDIWOUNDLTD.txt
python -m src.extractor data/contracts/05_supply__MEDIWOUNDLTD.txt --represent MediWound
```

Risk ratings are always from one party's point of view. `--represent` names that party; without it, the first party named in the contract is used. The result is saved to `results/<contract name>.json` (change the folder with `--out-dir`), and its `represented_party` field records whose side was taken.

## Review agent

`src/agent.py` is an agent built on Anthropic tool use (the SDK's tool runner). Claude decides which of four tools to call:

| Tool | What it does |
|---|---|
| `extract_clauses` | Runs the clause extractor above |
| `compare_to_playbook` | Sets each clause against the firm's preferred positions in `data/playbook.json` |
| `find_missing_clauses` | Lists absent clauses, and checks the text for standard protections such as force majeure and insurance |
| `draft_memo` | Saves a one-page memo (summary, red flags, missing protections, negotiation points) to `results/<contract name>_memo.md` |

```bash
python -m src.agent data/contracts/05_supply__MEDIWOUNDLTD.txt --represent MediWound
```

It prints the tools it called and a cost breakdown for each model call. A review of the MediWound contract cost about $0.14, of which about $0.09 was the extraction. Edit `data/playbook.json` to change the firm's positions.

## Cost

Clause extraction uses **Claude Sonnet 5.5** (`claude-sonnet-5-5`), set in `src/config.py`, at $2 per million input tokens and $10 per million output tokens.

A typical contract is about 5,000–20,000 input tokens, plus the model's reasoning and the JSON response as output. Expect roughly **$0.05–0.20 per contract**, or about $2–5 to process all 25 sample contracts. Each result includes a `usage` field with the actual token counts.

For the most careful review, set `MODEL = "claude-opus-5-5"` ($4 / $20 per million tokens), which roughly doubles the cost.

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
