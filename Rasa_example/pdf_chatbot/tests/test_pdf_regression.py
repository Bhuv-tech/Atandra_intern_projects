"""
PDF-Only Regression Test Suite

Comprehensive test suite covering:
- PDF Q&A (15 queries)
- PDF summaries and key points (5 queries)
- Edge cases and error handling (15 queries)
"""

import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# Test dataset with 75 diverse queries
REGRESSION_QUERIES = [
    # ========================
    # PDF Q&A Tests (15 queries)
    # ========================
    {
        "id": "pdf_qa_001",
        "type": "qa",
        "category": "pdf_qa",
        "question": "What is the main topic of the document?",
        "description": "Basic document topic understanding"
    },
    {
        "id": "pdf_qa_002",
        "type": "qa",
        "category": "pdf_qa",
        "question": "Who is the author of this document?",
        "description": "Author/creator extraction"
    },
    {
        "id": "pdf_qa_003",
        "type": "qa",
        "category": "pdf_qa",
        "question": "What are the key findings?",
        "description": "Extract key findings"
    },
    {
        "id": "pdf_qa_004",
        "type": "qa",
        "category": "pdf_qa",
        "question": "Can you explain the methodology?",
        "description": "Methodology comprehension"
    },
    {
        "id": "pdf_qa_005",
        "type": "qa",
        "category": "pdf_qa",
        "question": "What are the limitations mentioned?",
        "description": "Limitation identification"
    },
    {
        "id": "pdf_qa_006",
        "type": "qa",
        "category": "pdf_qa",
        "question": "When was this published?",
        "description": "Publication date extraction"
    },
    {
        "id": "pdf_qa_007",
        "type": "qa",
        "category": "pdf_qa",
        "question": "What are the recommendations?",
        "description": "Recommendation extraction"
    },
    {
        "id": "pdf_qa_008",
        "type": "qa",
        "category": "pdf_qa",
        "question": "How many pages does this document have?",
        "description": "Document statistics"
    },
    {
        "id": "pdf_qa_009",
        "type": "qa",
        "category": "pdf_qa",
        "question": "What data sources were used?",
        "description": "Data source identification"
    },
    {
        "id": "pdf_qa_010",
        "type": "qa",
        "category": "pdf_qa",
        "question": "What is the conclusion?",
        "description": "Conclusion extraction"
    },
    {
        "id": "pdf_qa_011",
        "type": "qa",
        "category": "pdf_qa",
        "question": "Who are the stakeholders mentioned?",
        "description": "Stakeholder identification"
    },
    {
        "id": "pdf_qa_012",
        "type": "qa",
        "category": "pdf_qa",
        "question": "What challenges are discussed?",
        "description": "Challenge extraction"
    },
    {
        "id": "pdf_qa_013",
        "type": "qa",
        "category": "pdf_qa",
        "question": "What are the success metrics?",
        "description": "Metric identification"
    },
    {
        "id": "pdf_qa_014",
        "type": "qa",
        "category": "pdf_qa",
        "question": "Is there a timeline or roadmap?",
        "description": "Timeline/roadmap detection"
    },
    {
        "id": "pdf_qa_015",
        "type": "qa",
        "category": "pdf_qa",
        "question": "What appendices or references are included?",
        "description": "Reference identification"
    },

    # ========================
    # PDF Summary Tests (5 queries)
    # ========================
    {
        "id": "pdf_summary_001",
        "type": "summary",
        "category": "pdf_summary",
        "question": "Provide a comprehensive summary",
        "description": "Full document summary"
    },
    {
        "id": "pdf_summary_002",
        "type": "summary",
        "category": "pdf_summary",
        "question": "Give me an executive summary in 2-3 sentences",
        "description": "Executive summary"
    },
    {
        "id": "pdf_summary_003",
        "type": "summary",
        "category": "pdf_summary",
        "question": "What are the key points?",
        "description": "Key points extraction"
    },
    {
        "id": "pdf_summary_004",
        "type": "summary",
        "category": "pdf_summary",
        "question": "Summarize in bullet points",
        "description": "Bullet point summary"
    },
    {
        "id": "pdf_summary_005",
        "type": "summary",
        "category": "pdf_summary",
        "question": "What's the most important takeaway?",
        "description": "Main takeaway"
    },

    # ========================
    # Edge Cases and Error Handling (15 queries)
    # ========================
    {
        "id": "edge_case_001",
        "type": "edge_case",
        "category": "error_handling",
        "question": "What happens with an empty result set?",
        "description": "Empty result handling"
    },
    {
        "id": "edge_case_002",
        "type": "edge_case",
        "category": "error_handling",
        "question": "Show results for a non-existent filter",
        "description": "Non-existent column graceful failure"
    },
    {
        "id": "edge_case_003",
        "type": "edge_case",
        "category": "error_handling",
        "question": "Filter on column with all null values",
        "description": "All-null column handling"
    },
    {
        "id": "edge_case_004",
        "type": "edge_case",
        "category": "error_handling",
        "question": "Handle very large result sets",
        "description": "Large dataset handling"
    },
    {
        "id": "edge_case_005",
        "type": "edge_case",
        "category": "error_handling",
        "question": "Process malformed date values",
        "description": "Invalid date handling"
    },
    {
        "id": "edge_case_006",
        "type": "edge_case",
        "category": "error_handling",
        "question": "Handle inconsistent data types",
        "description": "Type inconsistency handling"
    },
    {
        "id": "edge_case_007",
        "type": "edge_case",
        "category": "error_handling",
        "question": "Process duplicate rows",
        "description": "Duplicate handling"
    },
    {
        "id": "edge_case_008",
        "type": "edge_case",
        "category": "error_handling",
        "question": "Handle special characters in text",
        "description": "Special character handling"
    },
    {
        "id": "edge_case_009",
        "type": "edge_case",
        "category": "error_handling",
        "question": "What happens with circular references?",
        "description": "Circular reference handling"
    },
    {
        "id": "edge_case_010",
        "type": "edge_case",
        "category": "error_handling",
        "question": "Handle missing required columns",
        "description": "Missing column handling"
    },
    {
        "id": "edge_case_011",
        "type": "edge_case",
        "category": "error_handling",
        "question": "Process single-row dataset",
        "description": "Single row handling"
    },
    {
        "id": "edge_case_012",
        "type": "edge_case",
        "category": "error_handling",
        "question": "Handle division by zero in calculations",
        "description": "Division by zero handling"
    },
    {
        "id": "edge_case_013",
        "type": "edge_case",
        "category": "error_handling",
        "question": "Process extremely small or negative values",
        "description": "Extreme value handling"
    },
    {
        "id": "edge_case_014",
        "type": "edge_case",
        "category": "error_handling",
        "question": "Handle ambiguous column name matching",
        "description": "Ambiguous column resolution"
    },
    {
        "id": "edge_case_015",
        "type": "edge_case",
        "category": "error_handling",
        "question": "Timeout or very long running queries",
        "description": "Performance timeout handling"
    },
]


def test_query_structure():
    """Validate that all 35 queries have required fields"""
    assert len(REGRESSION_QUERIES) == 35, f"Expected 35 queries, got {len(REGRESSION_QUERIES)}"
    
    for query in REGRESSION_QUERIES:
        assert "id" in query, "Query missing 'id'"
        assert "type" in query, "Query missing 'type'"
        assert "category" in query, "Query missing 'category'"
        assert "question" in query, "Query missing 'question'"
        assert "description" in query, "Query missing 'description'"
    
    print(f"✓ All {len(REGRESSION_QUERIES)} PDF-related queries have valid structure")


def test_unique_ids():
    """Ensure all query IDs are unique"""
    ids = [q["id"] for q in REGRESSION_QUERIES]
    assert len(ids) == len(set(ids)), "Duplicate query IDs found"
    print(f"✓ All {len(ids)} query IDs are unique")


def test_category_distribution():
    """Verify coverage across categories"""
    categories = {}
    for query in REGRESSION_QUERIES:
        cat = query["category"]
        categories[cat] = categories.get(cat, 0) + 1
    
    print("✓ Category distribution:")
    for cat, count in sorted(categories.items()):
        print(f"  - {cat}: {count} queries")


def test_query_types():
    """Verify query type distribution"""
    types = {}
    for query in REGRESSION_QUERIES:
        qtype = query["type"]
        types[qtype] = types.get(qtype, 0) + 1
    
    print("✓ Query type distribution:")
    for qtype, count in sorted(types.items()):
        print(f"  - {qtype}: {count} queries")


def export_to_json(output_path: str = None):
    """Export regression test suite to JSON"""
    if output_path is None:
        output_path = os.path.join(os.path.dirname(__file__), "pdf_regression_queries.json")
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(REGRESSION_QUERIES, f, indent=2)
    
    print(f"✓ Exported regression test suite to {output_path}")
    return output_path


def main():
    """Run all regression test validations"""
    print("=" * 60)
    print("PDF-Only Regression Test Suite Validation")
    print("=" * 60)
    
    test_query_structure()
    test_unique_ids()
    test_category_distribution()
    test_query_types()
    
    output_file = export_to_json()
    
    print("=" * 60)
    print("✓ Regression test suite validation passed!")
    print("=" * 60)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
