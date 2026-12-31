#IMPORT
import chromadb
import modules.costanti as costanti
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore

def get_embed_model() -> HuggingFaceEmbedding:
    """
    Modello di embedding, da usare identico nella fase offline e in quella online.
    I modelli E5 richiedono i prefissi "query: " e "passage: ".
    """
    return HuggingFaceEmbedding(model_name=costanti.EMBEDDING_MODEL,
                                query_instruction="query: ", text_instruction="passage: ")

def build_index(nodes: list[TextNode]) -> VectorStoreIndex:
    """Calcola gli embedding, salva i vettori in Chroma e i nodi nel docstore (per BM25)."""
    Settings.embed_model = get_embed_model()

    client = chromadb.PersistentClient(path=costanti.CHROMA_DIR)
    try:
        client.delete_collection(costanti.COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(costanti.COLLECTION)

    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex(nodes=nodes, storage_context=storage_context)

    storage_context.docstore.add_documents(nodes)
    storage_context.persist(persist_dir=costanti.DOCSTORE_DIR)

    print(f"Elementi in Chroma: {collection.count()}")
    return index