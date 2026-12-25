import re
import arxiv
from langchain_tavily import TavilySearch
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun
from langchain_core.tools import tool
import wikipedia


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
        num_retries=2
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
            f"arXiv API returned HTTP {getattr(e, 'status', 'unknown')} (likely rate-limited on Streamlit Cloud). "
            "Inform the user that arXiv is temporarily busy and answer using your general knowledge or another tool."
        )
    except Exception as e:
        return f"An error occurred while searching arXiv: {str(e)}"

    if not results:
        return "No arXiv papers found."

    return "\n\n---\n\n".join(results)




# Set a neutral User-Agent.
wikipedia.wikipedia.USER_AGENT = "AIResearchAssistant/1.0"


def make_tools(tavily_key=None):
    """Web search is optional; missing Tavily credentials must not break PDF chat."""
    wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(
        top_k_results=3, doc_content_chars_max=1500
    ))
    tools = [search_arxiv, wiki]
    if tavily_key:
        tools.append(TavilySearch(max_results=3, tavily_api_key=tavily_key))
    return tools
