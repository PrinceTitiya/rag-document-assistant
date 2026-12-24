# src/embedding_manager.py

from langchain_huggingface import HuggingFaceEmbeddings


class EmbeddingManager:
    """
    Manages embedding model initialization.

    Runs a small sentence-transformer model on this machine: no API token,
    credits or per-call cost. The model is downloaded from Hugging Face on
    first use and read from the local cache after that.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
    ):
        self.model_name = model_name


    def get_embedding_model(self) -> HuggingFaceEmbeddings:
        """
        Initialize and return the local embedding model.

        Returns:
            HuggingFaceEmbeddings
        """

        return HuggingFaceEmbeddings(
            model_name=self.model_name,
            encode_kwargs={"normalize_embeddings": True},
        )
