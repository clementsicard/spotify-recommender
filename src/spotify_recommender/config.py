"""Module to load config."""

from pathlib import Path

import yaml

from spotify_recommender import defaults

from typing import Any


def _load_config(config_path: Path = defaults.DEFAULT_CONFIG) -> dict[str, Any]:
    """Loads the file at config_path."""
    try:
        with open(config_path) as f:
            config = yaml.load(f.read(), Loader=yaml.SafeLoader)
            return config
    except Exception as e:
        raise RuntimeError(f"Couldn't load config from '{config_path}'") from e


config = _load_config(defaults.DEFAULT_CONFIG)

OLLAMA_HOST: str = config["ollama"]["host"]
"""Ollama server host."""


OLLAMA_PORT: str = config["ollama"]["port"]
"""Ollama server port."""


EMBEDDING_MODEL: str = config["ollama"]["embedding_model"]
"""Embedding model."""


DB_HOST: str = config["db"]["host"]
"""Chroma DB host."""


DB_PORT: str = config["db"]["port"]
"""Chroma DB host."""
