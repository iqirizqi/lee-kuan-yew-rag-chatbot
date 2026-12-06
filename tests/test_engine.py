import unittest
from rag_engine import RAGEngine, validate_citations

class EngineTests(unittest.TestCase):
    def test_grouped_citations(self):
        self.assertTrue(validate_citations("Answer [LKY001, LKY009]", [{"doc_id":"LKY001"},{"doc_id":"LKY009"}])["passed"])
    def test_invalid_citation(self):
        self.assertFalse(validate_citations("Answer [LKY999]", [{"doc_id":"LKY001"}])["passed"])
    def test_abstention(self):
        engine = RAGEngine.__new__(RAGEngine)
        engine.retrieve = lambda *args: [{"similarity_score":0.01}]
        result = engine.ask("cake", generator=lambda *args: self.fail("must not generate"))
        self.assertFalse(result["api_called"])
        self.assertTrue(result["citation_validation"]["passed"])
    def test_mock_generation(self):
        engine = RAGEngine.__new__(RAGEngine)
        doc = dict(doc_id="LKY001",title="Example",year=2000,source_type="Speech",topic="Test",source_url="https://example.com",text="Example evidence",similarity_score=.7)
        engine.retrieve = lambda *args: [doc]
        result = engine.ask("question", generator=lambda prompt,system: "Documented Perspective [LKY001]")
        self.assertTrue(result["citation_validation"]["passed"])
        self.assertTrue(result["api_called"])

if __name__ == "__main__": unittest.main()
