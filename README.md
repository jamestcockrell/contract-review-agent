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
