"""Demo LCEL"""

from src.langchain_section.core.llm import get_llm
from src.langchain_section.config.settings import settings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

llm = get_llm()


# codigo
def demo_simple_chain() -> None:
    """Cadena simple"""

    # ChatPromptTemplate (role, contenido)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Eres un experto en {tema}. Responde de forma concisa, maximo 3 oraciones",
            ),
            ("human", "{pregunta}"),
        ]
    )

    # StrOutParser
    parser = StrOutputParser()

    # Cadena (Chain)
    chain = prompt | llm | parser

    response = chain.invoke({"tema": "Python", "pregunta": "Que es un decorador?"})

    print("Simple Chain")
    print(response)
    print()


def demo_steps_inspection() -> None:
    """Invoca cada componente"""
    prompt = ChatPromptTemplate.from_messages(
        [("system", "Eres un asistente tecnico."), ("human", "{pregunta}")]
    )

    parser = StrOutputParser()

    input_message = {"pregunta", "Que es una API REST"}

    # Paso 1 Prompt
    messages = prompt.invoke(input_message)
    print("Paso 1 - Prompt output")
    print(f"Tipo: {type(messages).__name__}")
    print(f"Mensajes: {messages.messages}")

    # Paso 2 LLM -> AIMessage
    ai_message = llm.invoke(messages)
    print("Paso 2 - LLM output")
    print(f"Tipo: {type(ai_message).__name__}")
    print(f"AIMessage: {ai_message}")
    print(f"Contenido: {ai_message.content[:100]}...")

    # Paso 3
    text = parser.invoke(ai_message)
    print("Paso 3 - Parser output")
    print(f"Tipo: {type(text).__name__}")
    print(f"Texto: {text[:100]}...")
    print()


def demo_batch() -> None:
    """Batch method"""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Clasifica el sentimiento. Responde SOLO: POSITIVO, NEGATIVO o NEUTRO",
            ),
            ("human", "{texto}"),
        ]
    )

    chain = prompt | llm | StrOutputParser()

    inputs = [
        {"texto": "Me encanta este framework, es increible."},
        {"texto": "El servidor estuvo caido 3 horas! Es inaceptable."},
        {"texto": "La version 2.0 ya está disponible."},
        {"texto": "La documantacion es bastante clara."},
    ]

    results = chain.batch(inputs)

    print("BATCH PROCESSING:")
    for input_message, result in zip(inputs, results):
        print(f" [{result}] {input_message['texto'][:50]}...")
    print()


def demo_streaming() -> None:
    """Metodo streaming"""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Explica conceptos tecnicos de forma clara."),
            ("human", "Explica que es {concepto} en 2 párrafos."),
        ]
    )

    chain = prompt | llm | StrOutputParser()

    print("STREAMING EN TIEMPO REAL.")
    print("IA: ", end="", flush=True)

    for chunk in chain.stream({"concepto": "La ventana de contexto en LLMs"}):
        print(chunk, end="", flush=True)

    print("\n")


def demo_passthrough() -> None:
    """Passthrough"""

    # Simula retriever
    def search_context(question: str) -> str:
        contexts = {
            "python": "Python fue creado por Guido Van Rossum en 1991.",
            "langchain": "LangChain es un framework para aplicaciones con LLMs.",
            "devtalles": "Una plataforma muy cool con instructores guapos",
        }

        for keyyword, ctx in contexts.items():
            if keyyword.lower() in question.lower():
                return ctx
        return "No se encontro contexto relevante."

    retriever = RunnableLambda(search_context)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Responde usando este contexto: \n{context}"),
            ("human", "{question}"),
        ]
    )

    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    response = chain.invoke("Que es Devtalles?")
    print("PASSTROUGH DEMO: ")
    print(response)
    print()


if __name__ == "__main__":
    print("=" * 60)
    print("LangChain LCEL - Fundamentos")
    # demo_simple_chain()
    # demo_steps_inspection()
    # demo_batch()
    # demo_streaming()
    demo_passthrough()
    print("=" * 60)
