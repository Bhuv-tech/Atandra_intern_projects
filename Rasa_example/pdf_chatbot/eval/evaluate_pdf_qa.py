import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from actions.actions import (
    get_latest_pdf_path,
    extract_pdf_text,
    answer_from_pdf,
    extract_summary,
    extract_key_points,
    SUMMARY_SENTENCES,
    KEY_POINT_SENTENCES,
)


def load_cases(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def contains_all(text: str, required):
    text_cf = text.casefold()
    return all(item.casefold() in text_cf for item in required)

def contains_any(text: str, required_any):
    text_cf = text.casefold()
    return any(item.casefold() in text_cf for item in required_any)


def main():
    data_path = os.path.join(os.path.dirname(__file__), "pdf_qa.json")
    cases = load_cases(data_path)

    pdf_path = get_latest_pdf_path()
    pdf_text = extract_pdf_text(pdf_path)
    if not pdf_text:
        print("No PDF found in uploaded_pdfs/ or PDF is unreadable.")
        return 1

    passed = 0
    for case in cases:
        ctype = case.get("type")
        if ctype == "qa":
            output = answer_from_pdf(pdf_text, case.get("question", ""))
        elif ctype == "summary":
            output = extract_summary(pdf_text, SUMMARY_SENTENCES)
        elif ctype == "key_points":
            output = " ".join(extract_key_points(pdf_text, KEY_POINT_SENTENCES))
        else:
            output = ""

        required = case.get("must_include", [])
        required_any = case.get("must_include_any", [])
        ok = contains_all(output, required)
        if ok and required_any:
            ok = contains_any(output, required_any)
        status = "PASS" if ok else "FAIL"
        print(f"{status} {case.get('id')}")
        if not ok:
            print("  Required:", required)
            if required_any:
                print("  Required any:", required_any)
            print("  Output:", output)
        else:
            passed += 1

    total = len(cases)
    print(f"Score: {passed}/{total} passed")
    return 0 if passed == total else 2


if __name__ == "__main__":
    sys.exit(main())
