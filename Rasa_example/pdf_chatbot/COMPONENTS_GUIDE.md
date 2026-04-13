# System Components Guide: PDF Chatbot

## Overview

This document describes the core components of the PDF Chatbot system after the removal of Excel/CSV data analysis features.

1. **PDF Regression Test Suite** - Comprehensive testing for document understanding.
2. **Hybrid PDF QA Action** - Core logic for retrieval-augmented generation.

---

## 1. PDF Regression Test Suite

### Location
- **Main Test File**: `tests/test_pdf_regression.py`
- **Exported Queries**: `tests/pdf_regression_queries.json`

### Purpose
Provides a structured testing framework covering 35 diverse queries:
- **PDF Q&A**: 15 queries testing document content understanding.
- **PDF Summaries**: 5 queries for summary and key-point extraction.
- **Edge Cases**: 15 queries for error handling (empty results, special characters, etc.).

### Usage

#### Run Test Validation
```bash
cd tests
python test_pdf_regression.py
```

#### Output
- Validates all 35 queries have required structure.
- Checks for unique query IDs.
- Displays category and type distribution.
- Exports queries to JSON for integration testing.

---

## 2. Hybrid PDF QA Action

### Location
- **Module**: `actions/actions.py`

### Purpose
The primary Rasa action for handling PDF-related questions. It uses a hybrid retrieval approach combining **TF-IDF** and **BM25** to find relevant document chunks.

### Key Features
- **Deterministic Retrieval**: Consistent results across runs using local vectorization.
- **Strict Hallucination Guard**: Prevents the assistant from answering questions not supported by the document context.
- **Metadata Extraction**: Attempts to extract author, publication date, and section headings from PDF metadata.
- **Table Support**: Basic extraction of tabular data from PDF pages using `pdfplumber`.

---

## Testing & Validation

To ensure the system is functioning correctly after the removal of Excel components:

```bash
# Validate Rasa NLU and Domain
rasa data validate

# Run the PDF regression suite
python tests/test_75_regression.py
```

Expected output should confirm that all 35 PDF-related queries are properly structured and that the Rasa configuration is consistent.
