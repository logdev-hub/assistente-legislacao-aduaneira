import os
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions
import PyPDF2
from typing import List, Dict

load_dotenv()

class AssistenteAduaneiro:
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.chroma_client = chromadb.Client()

        openai_ef = embedding_functions.OpenAIEmbeddingFunction(
            api_key=os.getenv("OPENAI_API_KEY"),
            model_name="text-embedding-ada-002"
        )

        self.collection = self.chroma_client.get_or_create_collection(
            name="legislacao_aduaneira",
            embedding_function=openai_ef
        )

    def processar_pdf(self, caminho_pdf: str) -> List[Dict]:
        """Extrai texto de PDF e divide em chunks"""
        chunks = []
        with open(caminho_pdf, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page_num, page in enumerate(pdf_reader.pages):
                texto = page.extract_text()
                # Divide em parágrafos (chunks de ~500 caracteres)
                paragrafos = texto.split('\n\n')
                for para in paragrafos:
                    if len(para) > 100:  # Filtra chunks muito pequenos
                        chunks.append({
                            'texto': para,
                            'pagina': page_num + 1,
                            'fonte': os.path.basename(caminho_pdf)
                        })
        return chunks

    def indexar_documentos(self, chunks: List[Dict]):
        """Adiciona chunks ao ChromaDB"""
        documentos = [chunk['texto'] for chunk in chunks]
        metadados = [{'pagina': chunk['pagina'], 'fonte': chunk['fonte']} for chunk in chunks]
        ids = [f"doc_{i}" for i in range(len(chunks))]

        self.collection.add(
            documents=documentos,
            metadatas=metadados,
            ids=ids
        )
        print(f"✅ {len(chunks)} chunks indexados com sucesso!")

    def buscar_contexto(self, pergunta: str, n_results: int = 3) -> List[Dict]:
        """Busca chunks relevantes no ChromaDB"""
        resultados = self.collection.query(
            query_texts=[pergunta],
            n_results=n_results
        )

        contextos = []
        for i in range(len(resultados['documents'][0])):
            contextos.append({
                'texto': resultados['documents'][0][i],
                'metadata': resultados['metadatas'][0][i]
            })
        return contextos

    def gerar_resposta(self, pergunta: str, contextos: List[Dict]) -> str:
        """Gera resposta usando GPT-4 com contexto"""

        # Monta o contexto formatado
        contexto_formatado = "\n\n".join([
            f"[Fonte: {ctx['metadata']['fonte']}, p. {ctx['metadata']['pagina']}]\n{ctx['texto']}"
            for ctx in contextos
        ])

        system_prompt = """Você é um assistente especializado em legislação aduaneira brasileira.
Seu papel é responder perguntas com base EXCLUSIVAMENTE nos documentos fornecidos.

INSTRUÇÕES:
1. Cite sempre a fonte (nome do documento e página) ao final da resposta
2. Se a informação não estiver nos documentos, responda "Não encontrei essa informação nos documentos disponíveis"
3. Use linguagem técnica mas acessível
4. Estruture respostas complexas em tópicos

FORMATO DE RESPOSTA:
[Resposta clara e objetiva]

Fonte: [Nome do documento, p. XX]
"""

        user_prompt = f"""CONTEXTO DOS DOCUMENTOS:
{contexto_formatado}

PERGUNTA DO USUÁRIO:
{pergunta}

Responda com base apenas nas informações acima."""

        response = self.client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3
        )

        return response.choices[0].message.content

    def perguntar(self, pergunta: str) -> str:
        """Método principal: busca contexto e gera resposta"""
        contextos = self.buscar_contexto(pergunta)
        resposta = self.gerar_resposta(pergunta, contextos)
        return resposta


# Exemplo de uso
if __name__ == "__main__":
    assistente = AssistenteAduaneiro()

    # Indexar documentos (executar apenas uma vez)
    # chunks = assistente.processar_pdf("documentos/regulamento_aduaneiro.pdf")
    # assistente.indexar_documentos(chunks)

    # Fazer perguntas
    pergunta = "Quais são os requisitos para exportação de produtos agrícolas?"
    resposta = assistente.perguntar(pergunta)
    print(f"\n🤖 Resposta:\n{resposta}")
