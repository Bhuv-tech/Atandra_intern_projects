from embeddings.llm import search_and_query
import asyncio

async def test_nl():
    question = "Show me the GST numbers and billing addresses for all customers who have orders over 10000"
    print(f"Question: {question}")
    result = await search_and_query(question)
    print("--- GENERATED SQL ---")
    print(result.get("sql"))
    print("----------------------")

if __name__ == "__main__":
    asyncio.run(test_nl())
