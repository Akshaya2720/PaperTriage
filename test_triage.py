import unittest
from langgraph.checkpoint.memory import InMemorySaver
from triage import workflow, Finding, Command, records, DEMO


class Tests(unittest.TestCase):
    def run_case(self, verdict, quote, abstract="Evidence here"):
        def judge(item):
            return Finding(verdict=verdict, quote=quote, reason="fixture")
        graph = workflow(judge, InMemorySaver())
        cfg = {"configurable": {"thread_id": "test"}}
        result = graph.invoke(dict(title="Test", abstract=abstract, criteria=["a", "b"]), cfg)
        self.assertEqual(len(result["findings"]), 2)
        self.assertIn("__interrupt__", result)
        return graph.invoke(Command(resume=dict(decision="defer", note="check")), cfg)

    def test_override(self):
        row = self.run_case("yes", "Evidence here")
        self.assertEqual((row["proposal"], row["decision"]), ("include", "defer"))

    def test_contradiction(self):
        self.assertEqual(self.run_case("no", "Evidence here")["proposal"], "exclude")

    def test_fabrication(self):
        self.assertEqual(self.run_case("yes", "invented")["proposal"], "uncertain")

    def test_missing(self):
        self.assertEqual(self.run_case("no", "", "")["proposal"], "uncertain")

    def test_duplicates(self):
        self.assertEqual(len(list(records(DEMO + "\n" + DEMO))), 2)
