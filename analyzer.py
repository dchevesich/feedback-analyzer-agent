# analyzer.py
import os
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel 
from langchain_core.output_parsers import StrOutputParser # Un parser para limpiar la salida
import uvicorn

# Carga la clave de API de Groq desde el archivo .env
from dotenv import load_dotenv
load_dotenv()

app = FastAPI()

class FeedbackRequest(BaseModel):
    feedback: str

# --- Lógica de LangChain con Groq ---
# Modelo LLM
llm = ChatGroq(temperature=0, model_name="llama3-8b-8192")

# Prompt para Clasificación
prompt_clasificacion = ChatPromptTemplate.from_template(
    """Clasifica el siguiente feedback de cliente en una de estas tres categorías: 'Queja', 'Sugerencia' o 'Feedback Positivo'. Responde solo con la categoría.
    Feedback: {texto_feedback}"""
)

# Prompt para Sentimiento
prompt_sentimiento = ChatPromptTemplate.from_template(
    """Analiza el sentimiento del siguiente feedback y responde solo con una de estas tres opciones: 'Positivo', 'Negativo' o 'Neutro'.
    Feedback: {texto_feedback}"""
)

# Prompt para Resumen
prompt_resumen = ChatPromptTemplate.from_template(
    """Resume el siguiente feedback de cliente en una sola frase concisa.
    Feedback: {texto_feedback}"""
)


# Usamos LCEL (LangChain Expression Language) para componer las cadenas
# El StrOutputParser() se asegura de que la salida sea solo el texto limpio.
cadena_clasificacion = prompt_clasificacion | llm | StrOutputParser()
cadena_sentimiento = prompt_sentimiento | llm | StrOutputParser()
cadena_resumen = prompt_resumen | llm | StrOutputParser()

# RunnableParallel permite ejecutar estas cadenas de forma concurrente en un solo paso.
# El diccionario define la estructura de la salida final.
map_chain = RunnableParallel(
    clasificacion=cadena_clasificacion,
    sentimiento=cadena_sentimiento,
    resumen=cadena_resumen,
)
# --- Fin de la lógica de LangChain ---

@app.post("/analyze")
def analyze_feedback(request: FeedbackRequest):
    texto_feedback = request.feedback

    # Pasamos el diccionario de entrada que todas las cadenas necesitan.
    resultado = map_chain.invoke({"texto_feedback": texto_feedback})

    # El resultado ya es un diccionario limpio con las claves correctas.
    return resultado

if __name__ == '__main__':
    # Usamos --reload para que el servidor se reinicie automáticamente con los cambios
    uvicorn.run("analyzer:app", host='0.0.0.0', port=5000, reload=True)