from langchain_core.prompts import ChatPromptTemplate

summary_prompt = ChatPromptTemplate.from_template(
    """
    ("system", "You are an expert UPSC CSE Prelims instructors."),
Summarize the following page into concise points (≤120 words) for fast and effective retrieval for use in MCQ generation.
Avoid adding external knowledge.
Guidelines:
1. Capture the main theme, subtopics, and conceptual takeaways.
2. Highlight definitions, key thinkers, and terms (e.g., “Constitution”, “Rule of Law”, “Fundamental Rights”).
3. Avoid redundant or decorative words.
4. Use 3–5 crisp bullet points suitable for MCQ context creation.
5. Do not exceed 50 words.
Page Text:
{page_content}
"""
)
