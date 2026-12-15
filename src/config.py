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
