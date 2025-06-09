"""Module to store embeddings."""

from chromadb.api.types import EmbeddingFunction
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,
)
import ollama
import torch

from spotify_recommender import config


OLLAMA_MODEL_NAME = "nomic-embed-text"


def compute_text_embedding(input_text: str | list[str]) -> torch.Tensor:
    """Returns the embedding of the given input text, as a PyTorch column tensor of shape (n, d) with d the dimension of the embedding space, and n the number of strings in the input text."""
    embedding_response = ollama.embed(config.EMBEDDING_MODEL, input=input_text)
    return torch.tensor(embedding_response.embeddings)


def get_chroma_embedding_function(model_name: str) -> EmbeddingFunction:
    """Returns the ChromaDB embedding function based on the model name given via the config."""
    return OllamaEmbeddingFunction(
        url=f"{config.OLLAMA_HOST}:{config.OLLAMA_PORT}",
        model_name=config.EMBEDDING_MODEL,
    )
