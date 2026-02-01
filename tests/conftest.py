"""Pytest configuration and shared fixtures for tests."""

import datetime as dt
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pytest

# Add the project root to sys.path so that 'photobook' can be imported
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from photobook.rect import GridRect, inches_to_grid  # noqa: E402
from photobook.photo import Photo  # noqa: E402
from photobook.collage import Config  # noqa: E402


@dataclass
class MockConfig:
    """Mock configuration for testing populate_sizes()."""

    page_w_in: float = 14.0
    page_h_in: float = 11.0
    dpi: int = 300
    margin_in: float = 0.25
    bleed_in: float = 0.5
    face_safe_in: float = 0.5
    scale: float = 1.0

    @property
    def margin_grid(self) -> int:
        return inches_to_grid(self.margin_in)


@pytest.fixture
def default_config() -> Config:
    """Return a default Config for testing."""
    return Config()


@pytest.fixture
def small_page_config() -> Config:
    """Return a Config with smaller page dimensions for faster tests."""
    return Config(page_w_in=8.0, page_h_in=6.0)


def make_test_photo(
    photo_id: int = 0,
    outer_w_grid: int = 20,
    outer_h_grid: int = 16,
    face_count: int = 0,
    face_rects_grid: Optional[list[GridRect]] = None,
    capture_dt: Optional[dt.datetime] = None,
    path: Optional[str] = None,
) -> Photo:
    """Create a Photo for testing with grid dimensions set.

    Args:
        photo_id: Unique identifier for the photo
        outer_w_grid: Outer width in grid units (includes margin)
        outer_h_grid: Outer height in grid units (includes margin)
        face_count: Number of faces in the photo
        face_rects_grid: Face rectangles in grid units relative to inner rect
        capture_dt: Capture datetime (defaults to 2024-01-01 12:00:00 + photo_id seconds)
        path: File path (defaults to /test/photo_{photo_id}.jpg)

    Returns:
        Photo instance with all sizing fields populated
    """
    if capture_dt is None:
        capture_dt = dt.datetime(2024, 1, 1, 12, 0, photo_id)
    if path is None:
        path = f"/test/photo_{photo_id}.jpg"

    photo = Photo(
        id=photo_id,
        path=path,
        capture_dt=capture_dt,
        day=capture_dt.date(),
        w_px=3000,
        h_px=2000,
    )
    # Set grid dimensions directly (normally done by populate_sizes)
    # margin_grid = 1 (0.25" = 1 grid unit)
    photo.inner_w_grid = outer_w_grid - 2
    photo.inner_h_grid = outer_h_grid - 2
    photo.outer_w_grid = outer_w_grid
    photo.outer_h_grid = outer_h_grid
    photo.face_count = face_count
    photo.face_rects_grid = face_rects_grid or []
    # Set pixel dimensions (grid_to_pixels: 1 grid = 75px at 300 DPI)
    photo.inner_w_px = photo.inner_w_grid * 75  # 0.25 * 300
    photo.inner_h_px = photo.inner_h_grid * 75
    return photo


@pytest.fixture
def sample_photos() -> list[Photo]:
    """Return a list of sample photos for integration testing."""
    return [make_test_photo(i, outer_w_grid=20, outer_h_grid=16) for i in range(5)]


@pytest.fixture
def photos_with_faces() -> list[Photo]:
    """Return photos with face detection data."""
    photos = []
    for i in range(3):
        face = GridRect(5, 4, 4, 4)  # Face in center of inner rect
        photo = make_test_photo(
            photo_id=i,
            outer_w_grid=20,
            outer_h_grid=16,
            face_count=1,
            face_rects_grid=[face],
        )
        photos.append(photo)
    return photos


@pytest.fixture
def mixed_size_photos() -> list[Photo]:
    """Return photos with varying sizes."""
    return [
        make_test_photo(0, outer_w_grid=15, outer_h_grid=12),  # Small
        make_test_photo(1, outer_w_grid=20, outer_h_grid=16),  # Medium
        make_test_photo(2, outer_w_grid=25, outer_h_grid=20),  # Large
        make_test_photo(3, outer_w_grid=18, outer_h_grid=14),  # Medium
        make_test_photo(4, outer_w_grid=22, outer_h_grid=18),  # Medium-large
    ]
