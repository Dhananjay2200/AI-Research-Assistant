from langchain_tavily import TavilySearch
from dotenv import load_dotenv
from langchain_community.utilities import ArxivAPIWrapper,WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun,WikipediaQueryRun
import os
import wikipedia
import streamlit as st

load_dotenv()

api_key = os.getenv("TAVILY_API_KEY")


if not api_key:
    api_key = st.secrets.get("TAVILY_API_KEY")
web_tools = TavilySearch(max_results=3,
                        tavily_api_key=api_key)


# arxiv_wrapper = ArxivAPIWrapper(top_k_results=3,doc_content_chars_max=500)
# arxiv = ArxivQueryRun(api_wrapper=arxiv_wrapper)

import arxiv
from langchain_core.tools import tool


import re


@tool
def search_arxiv(query: str) -> str:
    """Search arXiv for scientific and academic research papers."""
    
    # 1. Clean the query to remove special characters that can trigger HTTP errors
    clean_query = re.sub(r"[^\w\s-]", " ", query).strip()
    if not clean_query:
        return "Invalid search query provided."

    # 2. Respect arXiv's 3-second rate limit and add extra retries
    client = arxiv.Client(
        page_size=3,
        delay_seconds=3.5,
        num_retries=5
    )

    search = arxiv.Search(
        query=clean_query,
        max_results=3,
        sort_by=arxiv.SortCriterion.Relevance
    )

    results = []

    # 3. Catch HTTP and connection errors so the agent recovers gracefully
    try:
        for paper in client.results(search):
            authors = ", ".join(author.name for author in paper.authors)

            results.append(
                f"""Title: {paper.title}
                Authors: {authors}
                Published: {paper.published.strftime('%Y-%m-%d')}
                Summary:
                {paper.summary}
                Paper URL:
                {paper.entry_id}"""
                            )

    except arxiv.HTTPError as e:
        return (
            f"arXiv API returned HTTP {e.status} (likely rate-limited on Streamlit Cloud). "
            "Inform the user that arXiv is temporarily busy and answer using your general knowledge or another tool."
        )
    except Exception as e:
        return f"An error occurred while searching arXiv: {str(e)}"

    if not results:
        return "No arXiv papers found."

    return "\n\n---\n\n".join(results)




# Set a custom User-Agent
wikipedia.wikipedia.USER_AGENT = (
    "MyLangChainApp/1.0 (dhananjaykarena@gmail.com)"
)
wiki_wrapper = WikipediaAPIWrapper(top_k_results=3,doc_content_chars_max=500)
wiki = WikipediaQueryRun(api_wrapper=wiki_wrapper)

Tools = [web_tools,search_arxiv,wiki]


