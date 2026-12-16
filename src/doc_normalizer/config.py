"""Centralized operational limits and runtime configuration."""

# Upload and HTTP request limits
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
MAX_NORMALIZE_REQUEST_BODY_BYTES = 11 * 1024 * 1024

# Input image limits
MAX_IMAGE_DIMENSION = 8_000
MAX_IMAGE_PIXELS = 20_000_000

# Output image limits after deskew
MAX_OUTPUT_IMAGE_DIMENSION = 12_000
MAX_OUTPUT_IMAGE_PIXELS = 40_000_000

# Per-process admission control
DEFAULT_MAX_CONCURRENT_REQUESTS = 1
MAX_CONCURRENT_REQUESTS_ENV = "DOC_NORMALIZER_MAX_CONCURRENT_REQUESTS"
