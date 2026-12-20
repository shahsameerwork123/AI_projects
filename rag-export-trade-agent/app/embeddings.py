"""
Embedding model factory, shared by ingest.py, agent.py and compare_retrieval.py
so documents and questions are always embedded the same way.

Settings come from config.yaml -> embeddings:
    model_name    : Hugging Face model id (runs locally)
    query_prefix  : text added in front of QUESTIONS only (BGE models need it;
                    documents are embedded without it)
    normalize     : unit-length vectors, so FAISS distance = cosine similarity
"""
import warnings

from langchain_core._api.deprecation import LangChainDeprecationWarning

# langchain_community's HuggingFaceEmbeddings works fine but warns that it moved
# to the separate langchain-huggingface package. Silence that one notice.
warnings.filterwarnings("ignore", category=LangChainDeprecationWarning)

from langchain_community.embeddings import HuggingFaceEmbeddings  # noqa: E402


class PrefixedQueryEmbeddings(HuggingFaceEmbeddings):
    """HuggingFaceEmbeddings that adds a prefix to every query before embedding."""
    query_prefix: str = ""

    def embed_query(self, text: str):
        return super().embed_query(self.query_prefix + text)


def make_embeddings(model_name: str, query_prefix: str = "", normalize: bool = True):
    kwargs = dict(model_name=model_name, encode_kwargs={"normalize_embeddings": normalize})
    if query_prefix:
        return PrefixedQueryEmbeddings(query_prefix=query_prefix, **kwargs)
    return HuggingFaceEmbeddings(**kwargs)


def embeddings_from_config(config: dict):
    cfg = config["embeddings"]
    return make_embeddings(
        model_name=cfg["model_name"],
        query_prefix=cfg.get("query_prefix", ""),
        normalize=cfg.get("normalize", True),
    )
