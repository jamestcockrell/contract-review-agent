"""Central settings for the contract review agent."""

from dotenv import load_dotenv

# Load ANTHROPIC_API_KEY (and anything else) from the project's .env file.
load_dotenv()

# Claude model used for clause extraction. Sonnet keeps costs low; switch to
# "claude-opus-5-5" for the most careful review at about twice the price.
MODEL = "claude-sonnet-5-5"

# How hard the model thinks: "low" | "medium" | "high" | "xhigh" | "max".
# Contract risk review is judgment-heavy, so default to "high".
EFFORT = "high"

# Upper bound on the response length (thinking + JSON). The request is
# streamed, so a large ceiling won't cause HTTP timeouts.
MAX_TOKENS = 64000

# --- Review agent (src/agent.py) ------------------------------------------- #
# The agent decides which tools to call and writes the memo. "medium" effort is
# a good balance for multi-step tool use; raise to "high" for tougher contracts.
AGENT_EFFORT = "medium"

# Per-turn output ceiling for the agent loop (thinking + tool calls + memo).
AGENT_MAX_TOKENS = 16000

# Safety stop: the most model turns one review may take.
AGENT_MAX_TURNS = 15

# USD per million tokens, used to report what a run cost. Cache writes are the
# 5-minute rate. A model missing from this table is reported without a price.
PRICES = {
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_write": 2.50, "cache_read": 0.10},
    "claude-sonnet-5": {"input": 2.00, "output": 10.00, "cache_write": 2.50, "cache_read": 0.20},
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_write": 5.00, "cache_read": 0.20},
}
