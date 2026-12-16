from pydantic import BaseModel, Field


class NormalizationResponse(BaseModel):
    """Response schema for document image normalization."""

    detected_skew_degrees: float = Field(
        ...,
        description=(
            "Estimated source-image skew angle in degrees. "
            "The applied correction uses the inverse rotation angle."
        ),
    )
    processing_time_ms: float = Field(
        ...,
        description="Total processing time in milliseconds.",
    )
    image_base64: str = Field(
        ...,
        description=(
            "Deskewed, shadow-corrected grayscale JPEG encoded in Base64. "
            "The long side is at most 3000 pixels."
        ),
    )
