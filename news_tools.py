
import os
import json
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

API_KEY = os.getenv("FREE_NEWS_API_KEY")

BASE_URL = "https://api.freenewsapi.io/v1"


@tool
def search_news(topic: str) -> str:
    """
    Search for recent news articles based on a topic.

    Use this tool when you need to discover news articles
    related to a user's research query.

    Returns article UUID, title, publisher and publication date.
    """

    if not API_KEY:
        return "Error: FREE_NEWS_API_KEY is missing."

    url = f"{BASE_URL}/news"

    headers = {
        "x-api-key": API_KEY
    }

    params = {
        "in_title": topic,
        "limit": 10,
        "order_by": "recent"
    }

    try:

        response = requests.get(
            url,
            headers=headers,
            params=params,
            timeout=20
        )

        response.raise_for_status()

        data = response.json()

        articles = data.get("data", [])

        structured_articles = []

        seen = set()

        for article in articles:

            uuid = article.get("uuid")

            if not uuid or uuid in seen:
                continue

            seen.add(uuid)

            structured_articles.append({

                "uuid": uuid,

                "title": article.get("title"),

                "publisher": article.get("publisher"),

                "published_at": article.get("published_at")

            })

        return json.dumps(
            structured_articles,
            ensure_ascii=False
        )

    except requests.exceptions.RequestException as error:

        return f"News search failed: {str(error)}"



@tool
def get_article_details(article_uuid: str) -> str:
    """
    Retrieve the full details of a news article using its UUID.

    Use this tool when you need the full content of an article
    discovered through search_news.

    Returns title, publisher, publication date, URL,
    description and article body.
    """

    if not API_KEY:
        return "Error: FREE_NEWS_API_KEY is missing."

    url = f"{BASE_URL}/details"

    headers = {
        "x-api-key": API_KEY
    }

    params = {
        "uuid": article_uuid
    }

    try:

        response = requests.get(
            url,
            headers=headers,
            params=params,
            timeout=20
        )

        response.raise_for_status()

        data = response.json()

        article = data.get("data", {})

        if not article:
            return "No article details found."

        details = {

            "uuid": article_uuid,

            "title": article.get("title"),

            "publisher": article.get("publisher"),

            "published_at": article.get("published_at"),

            "url": article.get("url"),

            "description": article.get("description"),

            "body": (article.get("body") or "")[:12000]

        }

        return json.dumps(
            details,
            ensure_ascii=False
        )

    except requests.exceptions.RequestException as error:

        return f"Article retrieval failed: {str(error)}"
