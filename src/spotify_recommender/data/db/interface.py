"""Methods to interact with the vector database."""

import chromadb

from spotify_recommender import config
from spotify_recommender import defaults
from spotify_recommender import embeddings
from spotify_recommender.data.source.types import SpotifyTrack


class DBInterface:
    """Module to interact with ChromaDB."""

    def __init__(self) -> None:
        """Constructor."""
        self.chroma_client = chromadb.HttpClient(
            host=config.DB_HOST,
            port=config.DB_PORT,
        )
        self.chroma_client.heartbeat()
        self.collection = self.chroma_client.get_or_create_collection(
            name=defaults.DEFAULT_COLLECTION,
            embedding_function=embeddings.get_chroma_embedding_function(),
        )

    def ingest(self, tracks: list[SpotifyTrack]) -> None:
        """Method to ingest a collection of Spotify tracks to the ChromaDB instance."""
        ids = [hash(track) for track in tracks]
        self.collection.add(ids=ids, documents=[])
