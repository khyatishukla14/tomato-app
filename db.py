"""
Database module for Tomato Leaf Disease Detector.

Provides SQLite helper functions for storing predictions and managing saved images.
"""

import sqlite3
import os
import shutil
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Optional

# Database file and saved images folder
_DB_PATH = Path(__file__).with_name("predictions.db")
_SAVED_IMAGES_DIR = Path(__file__).with_name("saved_images")


def init_db() -> None:
    """
    Initialize the database: create tables and saved_images directory if they don't exist.
    """
    # Create saved_images directory
    _SAVED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(_DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                image_path TEXT NOT NULL,
                predicted TEXT NOT NULL,
                confidence REAL NOT NULL
            )
        """)
        conn.commit()


def _generate_saved_filename(original_path: str) -> str:
    """
    Generate a unique filename for the saved image copy.
    Format: YYYYMMDD_HHMMSS_<original_filename>
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    original_name = Path(original_path).name
    # Sanitize filename (remove any problematic characters)
    safe_name = "".join(c for c in original_name if c.isalnum() or c in "._- ")
    return f"{timestamp}_{safe_name}"


def add_prediction(src_image_path: str, predicted: str, confidence: float) -> int:
    """
    Add a prediction to the database. Copies the source image to saved_images/
    and stores the copy's path.

    Args:
        src_image_path: Path to the original image file.
        predicted: The predicted disease label (display name).
        confidence: Confidence score between 0 and 1.

    Returns:
        The ID of the newly inserted prediction row.

    Raises:
        Exception: If the source image cannot be copied or database operation fails.
    """
    src_path = Path(src_image_path)
    if not src_path.exists() or not src_path.is_file():
        raise Exception(f"Source image not found: {src_image_path}")

    # Generate destination path
    saved_filename = _generate_saved_filename(src_image_path)
    dest_path = _SAVED_IMAGES_DIR / saved_filename

    try:
        # Copy the image
        shutil.copy2(src_path, dest_path)
    except Exception as e:
        raise Exception(f"Failed to copy image: {e}")

    created_at = datetime.now().isoformat(timespec="seconds")

    try:
        with sqlite3.connect(_DB_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO predictions (created_at, image_path, predicted, confidence)
                VALUES (?, ?, ?, ?)
                """,
                (created_at, str(dest_path), predicted, confidence)
            )
            conn.commit()
            return cursor.lastrowid
    except Exception as e:
        # If DB insert fails, clean up the copied file
        try:
            dest_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise Exception(f"Database insert failed: {e}")


def get_all_predictions() -> List[Tuple]:
    """
    Retrieve all predictions from the database, newest first.

    Returns:
        List of tuples: (id, created_at, image_path, predicted, confidence)
    """
    with sqlite3.connect(_DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, created_at, image_path, predicted, confidence
            FROM predictions
            ORDER BY created_at DESC
            """
        )
        return cursor.fetchall()


def delete_prediction(prediction_id: int) -> bool:
    """
    Delete a prediction by ID. Also deletes the associated saved image file.

    Args:
        prediction_id: The ID of the prediction to delete.

    Returns:
        True if a row was deleted, False if no row with that ID existed.

    Raises:
        Exception: If database operation fails.
    """
    # First, get the image path to delete the file
    image_path = None
    with sqlite3.connect(_DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT image_path FROM predictions WHERE id = ?", (prediction_id,))
        row = cursor.fetchone()
        if row:
            image_path = row[0]

    # Delete from database
    with sqlite3.connect(_DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))
        conn.commit()
        deleted = cursor.rowcount > 0

    # Delete the image file if it exists
    if deleted and image_path:
        try:
            Path(image_path).unlink(missing_ok=True)
        except Exception:
            # Log but don't raise - the DB record is already deleted
            pass

    return deleted