"""
Model Caching Utilities

Provides caching functionality to avoid reloading models multiple times.
"""

import logging
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

# Global cache dictionary
_CACHE: Dict[str, Any] = {}


def get_cached(key: str, loader: Callable[[], Any]) -> Any:
    """
    Get cached object or load it if not in cache.
    
    Args:
        key: Cache key identifier
        loader: Function to call if item not in cache
    
    Returns:
        Cached or newly loaded object
    """
    if key not in _CACHE:
        logger.debug(f"Cache miss for key: {key}")
        logger.info(f"Loading and caching: {key}")
        _CACHE[key] = loader()
        logger.debug(f"Cached: {key}")
    else:
        logger.debug(f"Cache hit for key: {key}")
    
    return _CACHE[key]


def set_cache(key: str, value: Any) -> None:
    """
    Manually set a cache entry.
    
    Args:
        key: Cache key identifier
        value: Object to cache
    """
    _CACHE[key] = value
    logger.debug(f"Manually cached: {key}")


def get_from_cache(key: str) -> Optional[Any]:
    """
    Get item from cache without loading.
    
    Args:
        key: Cache key identifier
    
    Returns:
        Cached object or None if not found
    """
    return _CACHE.get(key)


def is_cached(key: str) -> bool:
    """
    Check if key exists in cache.
    
    Args:
        key: Cache key identifier
    
    Returns:
        True if key is in cache, False otherwise
    """
    return key in _CACHE


def clear_cache(key: Optional[str] = None) -> None:
    """
    Clear cache entries.
    
    Args:
        key: Specific key to clear, or None to clear all
    """
    global _CACHE
    
    if key is None:
        logger.info("Clearing all cache entries")
        _CACHE.clear()
    elif key in _CACHE:
        logger.info(f"Clearing cache entry: {key}")
        del _CACHE[key]
    else:
        logger.warning(f"Cache key not found: {key}")


def cache_size() -> int:
    """
    Get number of items in cache.
    
    Returns:
        Number of cached items
    """
    return len(_CACHE)


def cache_keys() -> list:
    """
    Get list of all cache keys.
    
    Returns:
        List of cache key strings
    """
    return list(_CACHE.keys())


def cache_info() -> Dict[str, Any]:
    """
    Get detailed information about cache.
    
    Returns:
        Dictionary with cache statistics
    """
    info = {
        "size": len(_CACHE),
        "keys": list(_CACHE.keys()),
        "types": {key: type(value).__name__ for key, value in _CACHE.items()}
    }
    
    return info


class CachedModelLoader:
    """Context manager for cached model loading."""
    
    def __init__(self, key: str, loader: Callable[[], Any]):
        """
        Initialize cached loader.
        
        Args:
            key: Cache key
            loader: Loading function
        """
        self.key = key
        self.loader = loader
        self.model = None
    
    def __enter__(self):
        """Load or retrieve cached model."""
        self.model = get_cached(self.key, self.loader)
        return self.model
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Cleanup (currently does nothing, model stays cached)."""
        pass


def warm_cache(loaders: Dict[str, Callable[[], Any]]) -> None:
    """
    Pre-load multiple items into cache.
    
    Args:
        loaders: Dictionary mapping cache keys to loader functions
    """
    logger.info(f"Warming cache with {len(loaders)} items")
    
    for key, loader in loaders.items():
        try:
            get_cached(key, loader)
            logger.debug(f"✓ Cached: {key}")
        except Exception as e:
            logger.error(f"✗ Failed to cache {key}: {str(e)}")
    
    logger.info(f"Cache warming complete. Cache size: {cache_size()}")
