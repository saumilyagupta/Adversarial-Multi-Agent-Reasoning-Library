"""Utility functions for COT data generation."""

import uuid
from datetime import datetime
from typing import Any, Optional


def generate_id() -> str:
    """Generate a unique ID for COT records."""
    return str(uuid.uuid4())


def get_timestamp() -> str:
    """Get current timestamp in ISO format."""
    return datetime.now().isoformat()


def safe_get(data: dict, *keys, default: Any = None) -> Any:
    """
    Safely get nested dictionary values.
    
    Args:
        data: Dictionary to search
        *keys: Keys to traverse
        default: Default value if not found
        
    Example:
        safe_get(data, "agents", 0, "answer", default="")
    """
    current = data
    for key in keys:
        if isinstance(current, dict):
            current = current.get(key)
        elif isinstance(current, list) and isinstance(key, int):
            if 0 <= key < len(current):
                current = current[key]
            else:
                return default
        else:
            return default
        
        if current is None:
            return default
    
    return current if current is not None else default


def truncate_text(text: str, max_length: int = 1000) -> str:
    """
    Truncate text to max length with ellipsis.
    
    Args:
        text: Text to truncate
        max_length: Maximum length
        
    Returns:
        Truncated text
    """
    if not text or len(text) <= max_length:
        return text
    return text[:max_length - 3] + "..."


def sanitize_for_json(obj: Any) -> Any:
    """
    Recursively sanitize data for JSON serialization.
    
    Args:
        obj: Object to sanitize
        
    Returns:
        JSON-serializable object
    """
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_json(item) for item in obj]
    elif isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    elif isinstance(obj, datetime):
        return obj.isoformat()
    else:
        # Convert to string as fallback
        return str(obj)


def calculate_duration_ms(start_time: datetime, end_time: datetime) -> int:
    """
    Calculate duration in milliseconds.
    
    Args:
        start_time: Start timestamp
        end_time: End timestamp
        
    Returns:
        Duration in milliseconds
    """
    delta = end_time - start_time
    return int(delta.total_seconds() * 1000)


def format_confidence(confidence: float) -> float:
    """
    Format confidence to 0-1 range with 2 decimal places.
    
    Args:
        confidence: Confidence value
        
    Returns:
        Formatted confidence
    """
    return round(max(0.0, min(1.0, float(confidence))), 2)


