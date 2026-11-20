import unittest
from unittest.mock import patch

from keyword_index import tokenize
from query_expansion import expand_query
from query_filters import extract_filters, metadata_filters
from tools import ToolError, invoke


class CoreTests(unittest.TestCase):
    def test_identifier_tokenization(self):
        self.assertIn("e-1043", tokenize("Use E-1043"))

    def test_query_expansion_keeps_original_and_adds_variants(self):
        with patch("config.QUERY_EXPANSION_MODE", "deterministic"):
            variants = expand_query("pump maintenance procedure")
        self.assertEqual(variants[0], "pump maintenance procedure")
        self.assertGreater(len(variants), 1)

    def test_extended_metadata_filters(self):
        question = (
            "Show reports for Plant A, Floor 2, department Operations, "
            "machine M-12, document type manual, date 2025-01-15"
        )
        filters = extract_filters(question)
        self.assertEqual(filters["department"], "Operations")
        self.assertEqual(filters["machine"], "M-12")
        self.assertEqual(filters["document_type"], "manual")
        self.assertEqual(filters["date"], "2025-01-15")

    def test_date_range_filters(self):
        filters = extract_filters("Show reports after 2024")
        self.assertEqual(filters["date"], {"$gte": "2025-01-01"})

        filters = extract_filters("Show reports before 2024")
        self.assertEqual(filters["date"], {"$lt": "2024-01-01"})

        filters = extract_filters("Show reports between 2022 and 2024")
        self.assertEqual(
            filters["date"],
            {"$gte": "2022-01-01", "$lt": "2025-01-01"},
        )

    def test_extended_document_metadata(self):
        filters = metadata_filters(
            "Plant A | Floor 2 | Department Operations | Machine M-12 | "
            "Document type: manual | Date: 2025-01-15"
        )
        self.assertEqual(filters["department"], "Operations")
        self.assertEqual(filters["machine"], "M-12")
        self.assertEqual(filters["document_type"], "manual")
        self.assertEqual(filters["date"], "2025-01-15")

    def test_tools_reject_writes_and_unknown_names(self):
        with self.assertRaises(ToolError):
            invoke("unknown")
        with self.assertRaises(ToolError):
            invoke("delete_record")

if __name__ == "__main__":
    unittest.main()
