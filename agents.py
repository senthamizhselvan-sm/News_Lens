model = ChatGoogleGenerativeAI(
    model = "gemini-3.5-flash-lite"
)

prompt = ChatPromptTemplate.from_messages([
    ("system" , "You are news assistant help me to grab daily news as a simple story"),
    ("human" , "give me an detailed simple info about the news {topic}"),
])

chain = prompt | model

response = chain.invoke({
    "topic" : "Thalapathy Vijay"
})

print(response.content)
