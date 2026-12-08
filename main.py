from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import requests
import os

load_dotenv()

API_KEY = os.getenv("FREE_NEWS_API_KEY")


def search_news(topic):

    url = "https://api.freenewsapi.io/v1/news"

    headers = {
        "x-api-key": API_KEY
    }

    params = {
        "in_title": topic,
        "limit": 10,
        "order_by": "recent"
    }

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

    for article in articles:

        structured_articles.append({
            "uuid": article.get("uuid"),
            "title": article.get("title"),
            "publisher": article.get("publisher"),
            "published_at": article.get("published_at")
        })

    return structured_articles


def get_article_details(article_uuid):

    url = "https://api.freenewsapi.io/v1/details"

    headers = {
        "x-api-key": API_KEY
    }

    params = {
        "uuid": article_uuid
    }

    response = requests.get(
        url,
        headers=headers,
        params=params,
        timeout=20
    )

    response.raise_for_status()

    data = response.json()

    return data.get("data", {})

def preprocess_article(article, details):

    content = details.get("body")


    cleaned_article = {
        "uuid": article.get("uuid"),
        "title": details.get("title") or article.get("title"),
        "publisher": details.get("publisher") or article.get("publisher"),
        "published_at": article.get("published_at"),
        "url": details.get("url"),
        "content": content,
        "description": details.get("description")
    }

    return cleaned_article


news = search_news("artificial intelligence")

processed_articles = []

for article in news:

    try:

        details = get_article_details(article["uuid"])

        cleaned_article = preprocess_article(
            article,
            details
        )

        processed_articles.append(cleaned_article)

    except requests.exceptions.RequestException as error:

        print("Error:", error)

model = ChatGoogleGenerativeAI(
    model = "gemini-3.5-flash-lite"
)

news_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are a professional news analyst.

        Analyze the provided news article and generate
        a factual and concise analysis.

        Follow these rules:
        1. Only use information provided in the article.
        2. Never invent facts or statistics.
        3. If information is insufficient, mention it.
        4. Avoid unnecessary technical language.
        5. Keep the summary easy to understand.
        """
    ),

    (
        "human",
        """
        Article Title: {title}

        Publisher: {publisher}

        Published Date: {published_at}

        Article Content:
        {content}

        Analyze this article using the following structure:

        SUMMARY:
        KEY POINTS:
        CATEGORY:
        WHY IT MATTERS:
        """
    )

])



def analyze_news(article):

    content = article.get("content") or article.get("description")

    if not content:
        return {
            "error": "Insufficient data for analysis"
        }

    chain = news_prompt | model | StrOutputParser()

    try:

        res = chain.invoke({
            "title": article.get("title"),
            "publisher": article.get("publisher"),
            "published_at": article.get("published_at"),
            "content": content
        })

        return res

    except Exception as error:

        return {
            "error": str(error)
        }





print("\nTotal processed articles:", len(processed_articles))

for article in processed_articles:

    print("\nAnalyzing:", article["title"])

    analysis = analyze_news(article)

    print(analysis)

    print("-" * 60)
