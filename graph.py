from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.messages import HumanMessage

from langchain_openai import OpenAIEmbeddings
from langchain_core.tools import create_retriever_tool
from langchain_community.vectorstores import Chroma


load_dotenv(override=True)

llm = ChatOpenAI(model="gpt-4o", temperature=0)


texts = [
    "Je m'appelle Mohamed Youssfi, Je suis Professeur en Informatique et Intelligence artificielle",
    "Je travaille à l'ENSET Mohammedia, Université Hassan II de Casablanca",
    "J'ai obtenu mon doctorat d'état en 2015, Mon doctorat de troisième cycle en 1996 et mon diplôme de professeur agrégé",
    "En plus de l'informatique, je suis passionné par la musique et la culture",
    "J'aime aussi écrire des récits sur ma vie et j'aime la philosophie",
    "Je suis originaire de Ouarzazate, une ville au sud du Maroc",
    "Après les études de primaire et le collège à Ouarzazate, j'ai suivi mes études au lycée technique à Casablanca",
    "Après le baccalauréat, j'ai rejoint l'ENSET Mohammedia pendant 4 années d'études pour devenir Professeur",
    "J'ai travaillé à l'ENSET depuis 1991 pour y enseigner principalement l'informatique et les sciences",
    "En parallèle à mon travail de professeur, j'ai suivi mes études supérieures à la Faculté des sciences",
    "Où j'ai obtenu DEA, Doctorat de troisième cycle puis Doctorat d'Etat dans le domaine des systèmes"
]


embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = Chroma.from_texts(
    texts,
    embedding_model,
    collection_name="cv_collection"
)

retrieval = vectorstore.as_retriever(kwargs={"k": 5})

retrieval_tool = create_retriever_tool(
    retriever=retrieval,
    name="cv_search",
    description="Search information about me"
)


@tool
def send_mail(email: str, subject: str, content: str):
    """Send email to the given email with the provided subject and content"""
    print("*" * 50)
    print("send_mail tool invoked")
    print("*" * 50)
    return f"This email has been sent: destination : {email}, subject : {subject}, content : {content}"


@tool
def get_employee_info(name: str):
    """Get information about employee (name, salary, seniority)"""
    print("*" * 50)
    print("get_employee_info tool invoked")
    print("*" * 50)
    return {"name": name, "salary": 12000, "seniority": 5}


graph = create_agent(
    model=llm,
    tools=[get_employee_info, retrieval_tool, send_mail],
    system_prompt="answer the user question using prived tools",
)


resp = graph.invoke(
    input={"messages": [HumanMessage("Je veux connaitre le salaire de Yassine")]}
)

print(resp["messages"][-1].content)