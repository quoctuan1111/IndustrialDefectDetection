"""Shared category and file-type definitions for the Bottle dataset."""

IMAGE_EXTENSIONS = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"})
TEST_CATEGORIES = ("good", "broken_large", "broken_small", "contamination")
DEFECT_CATEGORIES = ("broken_large", "broken_small", "contamination")
