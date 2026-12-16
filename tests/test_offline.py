"""Offline tests: no network, no API credits. Fake clients stand in for Claude.

Run with:  python -m unittest discover tests
"""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from anthropic.lib.tools import ToolError

from src import agent, config, extractor
from src.extractor import CLAUSES, ContractExtraction

ROOT = Path(__file__).resolve().parent.parent
CONTRACTS = sorted((ROOT / "data" / "contracts").glob("*.txt"))
MEDIWOUND = ROOT / "data" / "contracts" / "05_supply__MEDIWOUNDLTD.txt"
GULF_SOUTH = ROOT / "data" / "contracts" / "23_affiliate__GULFSOUTHMEDICALSUPPLYINC.txt"
SAVED_RESULT = ROOT / "results" / "05_supply__MEDIWOUNDLTD.json"


def sample_extraction() -> ContractExtraction:
    """The saved MediWound result, as the model's parsed output."""
    data = json.loads(SAVED_RESULT.read_text(encoding="utf-8"))
    fields = {k: data[k] for k in ContractExtraction.model_fields}
    for name in CLAUSES:
        if fields[name] is not None:
            fields[name] = {k: v for k, v in fields[name].items() if k != "quote_verified"}
    return ContractExtraction(**fields)


def fake_message(*, stop_reason="end_turn", parsed=None, content=(), model=config.MODEL,
                 usage=None, category=None):
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category=category) if category else None,
        parsed_output=parsed,
        content=list(content),
        model=model,
        usage=usage or SimpleNamespace(input_tokens=1000, output_tokens=200,
                                       cache_creation_input_tokens=0, cache_read_input_tokens=0),
    )


class FakeExtractorClient:
    """Stands in for anthropic.Anthropic in extractor.extract_clauses."""

    def __init__(self, message):
        self.message = message
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    @contextmanager
    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        yield SimpleNamespace(get_final_message=lambda: self.message)


# --------------------------------------------------------------------------- #
class TestContracts(unittest.TestCase):
    def test_all_25_load(self):
        self.assertEqual(len(CONTRACTS), 25)
        for path in CONTRACTS:
            text = path.read_text(encoding="utf-8")  # strict: raises on bad bytes
            self.assertGreater(len(text.strip()), 1000, path.name)


class TestQuoteCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = MEDIWOUND.read_text(encoding="utf-8")

    def test_exact_quote(self):
        self.assertTrue(extractor._quote_found(
            "10.1 MediWound may terminate this Agreement at any time, by 6 (six) months prior notice in writing.",
            self.text))

    def test_whitespace_case_and_smart_quotes_ignored(self):
        self.assertTrue(extractor._quote_found(
            "this  SUPPLY Agreement (“Agreement”) was made", self.text))

    def test_ellipsis_joined_pieces(self):
        self.assertTrue(extractor._quote_found(
            "10.1 MediWound may terminate this Agreement at any time ... "
            "15.3 The parties submit to the exclusive jurisdiction of the courts of the State of New York.",
            self.text))

    def test_fabricated_quote_fails(self):
        self.assertFalse(extractor._quote_found(
            "CBC shall not manufacture or sell Bromelain SP to anyone in the world.", self.text))

    def test_one_word_changed_fails(self):
        self.assertFalse(extractor._quote_found(
            "10.1 MediWound may terminate this Agreement at any time, by 3 (three) months prior notice",
            self.text))

    def test_one_bad_piece_fails_whole_quote(self):
        self.assertFalse(extractor._quote_found(
            "10.1 MediWound may terminate this Agreement ... CBC may terminate on 1 day's notice", self.text))

    def test_empty_quote_fails(self):
        self.assertFalse(extractor._quote_found(" ... ", self.text))

    def test_quote_across_page_header_passes(self):
        self.assertTrue(extractor._quote_found(
            "CBC shall not nor shall permit any Affiliate or third party to manufacture, use, supply "
            "or sell Bromelain SP for utilization as an ingredient of any product", self.text))

    def test_repeated_signature_lines_still_verifiable(self):
        self.assertTrue(extractor._quote_found(
            "AGREED TO AND ACCEPTED as of December 14,", GULF_SOUTH.read_text(encoding="utf-8")))

    def test_strip_repeated_lines_removes_page_headers(self):
        stripped = extractor._strip_repeated_lines(self.text)
        self.assertEqual(self.text.count("Confidential treatment has been requested"), 23)
        self.assertNotIn("Confidential treatment has been requested", stripped)

    def test_redaction_count_excludes_page_headers(self):
        body = extractor._strip_repeated_lines(self.text)
        self.assertEqual(len(extractor.REDACTION_PATTERN.findall(body)), 42)


class TestExtractor(unittest.TestCase):
    def test_result_is_post_processed(self):
        client = FakeExtractorClient(fake_message(parsed=sample_extraction()))
        result = extractor.extract_clauses(MEDIWOUND.read_text(encoding="utf-8"),
                                           client=client, represent="MediWound")
        self.assertEqual(result["represent_requested"], "MediWound")
        self.assertEqual(result["redaction_markers"], 42)
        self.assertEqual(result["usage"], {"input_tokens": 1000, "output_tokens": 200})
        for name in CLAUSES:
            if result[name] is not None:
                self.assertIn("quote_verified", result[name])
        # The request carries the settings from config and the perspective.
        call = client.calls[0]
        self.assertEqual(call["model"], config.MODEL)
        self.assertEqual(call["output_config"], {"effort": config.EFFORT})
        self.assertIn("You represent: MediWound.", call["messages"][0]["content"])

    def test_default_perspective_is_first_party(self):
        client = FakeExtractorClient(fake_message(parsed=sample_extraction()))
        result = extractor.extract_clauses("Some contract text.", client=client)
        self.assertIsNone(result["represent_requested"])
        self.assertIn("first party named", client.calls[0]["messages"][0]["content"])

    def test_refusal_raises(self):
        client = FakeExtractorClient(fake_message(stop_reason="refusal", category="cyber"))
        with self.assertRaisesRegex(extractor.ExtractionError, "cyber"):
            extractor.extract_clauses("text", client=client)

    def test_max_tokens_raises(self):
        client = FakeExtractorClient(fake_message(stop_reason="max_tokens"))
        with self.assertRaisesRegex(extractor.ExtractionError, "MAX_TOKENS"):
            extractor.extract_clauses("text", client=client)

    def test_missing_parsed_output_raises(self):
        client = FakeExtractorClient(fake_message(parsed=None))
        with self.assertRaises(extractor.ExtractionError):
            extractor.extract_clauses("text", client=client)

    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            extractor.extract_clauses("   ", client=FakeExtractorClient(None))

    def test_save_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = extractor.save_result({"a": "é"}, "x/05_contract.txt", Path(tmp))
            self.assertEqual(path.name, "05_contract.json")
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"a": "é"})


class TestPlaybook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playbook = agent.load_playbook()

    def test_covers_exactly_the_10_clauses(self):
        self.assertEqual(set(self.playbook["clauses"]), set(CLAUSES))

    def test_clause_entries_complete(self):
        for name, entry in self.playbook["clauses"].items():
            self.assertIn(entry["importance"], {"critical", "important", "standard"}, name)
            for key in ("preferred_position", "acceptable_fallback", "negotiation_tip"):
                self.assertTrue(entry[key].strip(), f"{name}.{key}")
            self.assertTrue(entry["red_flags"], name)

    def test_standard_protections_complete(self):
        for item in self.playbook["standard_protections"]:
            self.assertTrue(item["name"] and item["why_it_matters"])
            self.assertTrue(all(k.strip() for k in item["keywords"]), item["name"])


# --------------------------------------------------------------------------- #
class TestAgentTools(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.session = agent.ReviewSession(MEDIWOUND, MEDIWOUND.read_text(encoding="utf-8"),
                                           "MediWound", out_dir=Path(self.tmp.name))
        self.client = FakeExtractorClient(fake_message(parsed=sample_extraction()))
        self.tools = {t.name: t for t in agent.build_tools(self.session, self.client, agent.load_playbook())}

    def tearDown(self):
        self.tmp.cleanup()

    def memo_args(self, **overrides):
        args = dict(headline="Sign after two fixes", summary="A supply agreement.",
                    red_flags=["**Cap:** none"], missing_protections=["**Force majeure:** absent"],
                    negotiation_points=["**Cap:** add one"])
        return {**args, **overrides}

    def test_tool_names_and_inputs(self):
        schemas = {name: t.to_dict()["input_schema"] for name, t in self.tools.items()}
        self.assertEqual(set(schemas), {"extract_clauses", "compare_to_playbook",
                                        "find_missing_clauses", "draft_memo"})
        self.assertEqual(schemas["extract_clauses"]["properties"], {})
        self.assertEqual(set(schemas["draft_memo"]["required"]),
                         {"headline", "summary", "red_flags", "missing_protections", "negotiation_points"})
        for name, t in self.tools.items():
            self.assertGreater(len(t.to_dict()["description"]), 50, name)

    def test_tools_need_extraction_first(self):
        for name, args in [("compare_to_playbook", {}), ("find_missing_clauses", {}),
                           ("draft_memo", self.memo_args())]:
            with self.assertRaises(ToolError, msg=name):
                self.tools[name].call(args)

    def test_extract_records_usage_and_saves(self):
        out = json.loads(self.tools["extract_clauses"].call({}))
        self.assertNotIn("usage", out)
        self.assertEqual(out["represented_party"], "MediWound Ltd.")
        self.assertEqual(self.session.usage[0].source, "extract_clauses tool")
        self.assertTrue((Path(self.tmp.name) / "05_supply__MEDIWOUNDLTD.json").exists())

    def test_compare_to_playbook(self):
        self.tools["extract_clauses"].call({})
        out = json.loads(self.tools["compare_to_playbook"].call({"clauses": ["renewal", "termination"]}))
        self.assertEqual(set(out["comparison"]), {"renewal", "termination"})
        self.assertIsNone(out["comparison"]["renewal"]["contract"])
        self.assertIn("clause absent", out["comparison"]["renewal"]["signals"][0])
        with self.assertRaises(ToolError):
            self.tools["compare_to_playbook"].call({"clauses": ["warranty"]})

    def test_find_missing_clauses(self):
        self.tools["extract_clauses"].call({})
        out = json.loads(self.tools["find_missing_clauses"].call({}))
        self.assertEqual([m["clause"] for m in out["missing_key_clauses"]], ["renewal"])
        status = {p["protection"]: p["status"] for p in out["standard_protections"]}
        self.assertEqual(status["Force majeure"], "absent")
        self.assertEqual(status["Insurance"], "present")

    def test_draft_memo_saves_markdown(self):
        self.tools["extract_clauses"].call({})
        reply = self.tools["draft_memo"].call(self.memo_args())
        self.assertIn("Memo saved", reply)
        memo = self.session.memo_path.read_text(encoding="utf-8")
        self.assertEqual(self.session.memo_path.name, "05_supply__MEDIWOUNDLTD_memo.md")
        for heading in ("## Summary", "## Red flags", "## Missing protections",
                        "## Suggested negotiation points", "**Prepared for:** MediWound Ltd."):
            self.assertIn(heading, memo)

    def test_draft_memo_rejects_long_or_empty(self):
        self.tools["extract_clauses"].call({})
        with self.assertRaisesRegex(ToolError, "one-page limit"):
            self.tools["draft_memo"].call(self.memo_args(summary="word " * 700))
        with self.assertRaisesRegex(ToolError, "empty"):
            self.tools["draft_memo"].call(self.memo_args(red_flags=[]))
        self.assertIsNone(self.session.memo_path)


class FakeAgentClient(FakeExtractorClient):
    """Fakes both the extractor call and the tool runner. The scripted turns
    name the tools to call; the fake runner runs them like the real one."""

    def __init__(self, turns, extraction_message):
        super().__init__(extraction_message)
        self.turns = turns
        self.runner_kwargs = None
        self.beta.messages.tool_runner = self._tool_runner

    def _tool_runner(self, **kwargs):
        self.runner_kwargs = kwargs
        tools = {t.name: t for t in kwargs["tools"]}
        client = self

        class Runner:
            closed = False

            def __iter__(self):
                for spec in client.turns:
                    calls = spec.get("calls", [])
                    content = [SimpleNamespace(type="tool_use", name=n, input=a) for n, a in calls]
                    yield fake_message(stop_reason=spec.get("stop", "tool_use" if calls else "end_turn"),
                                       content=content, category=spec.get("category"))
                    if self.closed:
                        return
                    for name, args in calls:
                        try:
                            tools[name].call(args)
                        except ToolError:
                            pass

            def close(self):
                self.closed = True

        return Runner()


class TestAgentLoop(unittest.TestCase):
    MEMO = dict(headline="h", summary="s", red_flags=["r"], missing_protections=[], negotiation_points=["n"])

    def run_agent(self, turns):
        client = FakeAgentClient(turns, fake_message(parsed=sample_extraction()))
        with tempfile.TemporaryDirectory() as tmp:
            session = agent.review_contract(MEDIWOUND, represent="MediWound", out_dir=Path(tmp),
                                            client=client, verbose=False)
            memo_exists = session.memo_path.exists()
        return session, client, memo_exists

    def test_full_review(self):
        session, client, memo_exists = self.run_agent([
            {"calls": [("extract_clauses", {})]},
            {"calls": [("compare_to_playbook", {}), ("find_missing_clauses", {})]},
            {"calls": [("draft_memo", self.MEMO)]},
            {},
        ])
        self.assertTrue(memo_exists)
        self.assertEqual(session.tool_calls, ["extract_clauses", "compare_to_playbook",
                                              "find_missing_clauses", "draft_memo"])
        self.assertEqual(len(session.usage), 5)  # 4 agent turns + 1 extraction
        kw = client.runner_kwargs
        self.assertEqual(kw["model"], config.MODEL)
        self.assertEqual(kw["output_config"], {"effort": config.AGENT_EFFORT})
        self.assertEqual(kw["max_iterations"], config.AGENT_MAX_TURNS)
        self.assertIn("MediWound", kw["messages"][0]["content"])
        # 5 calls x (1000 in x $2 + 200 out x $10) / 1M
        self.assertAlmostEqual(session.total_cost, 5 * 0.004)

    def test_no_memo_is_an_error(self):
        with self.assertRaisesRegex(agent.AgentError, "without saving a memo"):
            self.run_agent([{"calls": [("extract_clauses", {})]}, {}])

    def test_refusal_is_an_error(self):
        with self.assertRaisesRegex(agent.AgentError, "declined"):
            self.run_agent([{"stop": "refusal", "category": "bio"}])

    def test_max_tokens_is_an_error(self):
        with self.assertRaisesRegex(agent.AgentError, "token limit"):
            self.run_agent([{"stop": "max_tokens"}])


class TestCost(unittest.TestCase):
    def test_priced_model(self):
        u = agent.UsageRecord("x", "claude-sonnet-5-5", 1_000_000, 1_000_000, 1_000_000, 1_000_000)
        self.assertAlmostEqual(u.cost, 2.00 + 10.00 + 2.50 + 0.10)

    def test_unpriced_model(self):
        self.assertIsNone(agent.UsageRecord("x", "claude-unknown", 1, 1).cost)


if __name__ == "__main__":
    unittest.main()
