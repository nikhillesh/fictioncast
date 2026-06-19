"""Image provider abstractions.

Wraps DALL-E 3 and provides a mock implementation for testing without costs.
"""
from __future__ import annotations

import logging
import math
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

log = logging.getLogger(__name__)

class ImageProvider(ABC):
    """Abstract base class for image generation providers."""

    def __init__(self) -> None:
        self._total_cost: float = 0.0
        self.last_call_cost: float = 0.0

    @abstractmethod
    def generate_image(
        self,
        prompt: str,
        output_path: Path,
        style_profile: str = "",
        size: str | None = None,
    ) -> Path:
        """Generate an image from a prompt and save it to disk.

        Args:
            prompt: The image generation prompt.
            output_path: Path to save the resulting image (e.g. .png or .jpg).
            style_profile: Optional style keywords to append to the prompt.
            size: Optional size override (e.g. ``'1024x1792'``). When *None*,
                  the provider's default size is used.

        Returns:
            The path where the image was saved.
        """
        pass

    def get_cost(self) -> float:
        """Get the total accrued cost for this provider instance."""
        return self._total_cost

    def reset_cost(self) -> None:
        """Reset the accrued cost."""
        self._total_cost = 0.0


class OpenAIImage(ImageProvider):
    """OpenAI DALL-E 3 image generation provider."""

    # DALL-E 3 standard pricing per image
    # Note: HD quality is slightly more expensive, but standard is usually fine.
    # 1024x1024 standard is $0.040
    PRICING = {
        "dall-e-3": {
            "standard": 0.040,
            "hd": 0.080
        }
    }

    def __init__(
        self,
        model: str = "dall-e-3",
        quality: str = "standard",
        size: str = "1024x1024",
        api_key: str | None = None,
        max_retries: int = 3,
    ) -> None:
        super().__init__()
        import openai
        self.client = openai.OpenAI(api_key=api_key)
        self.model = model
        self.quality = quality
        self.size = size
        self.max_retries = max_retries

    def generate_image(
        self,
        prompt: str,
        output_path: Path,
        style_profile: str = "",
        size: str | None = None,
    ) -> Path:
        import httpx

        full_prompt = prompt
        if style_profile:
            full_prompt = f"{prompt}\n\nStyle: {style_profile}"

        # Truncate prompt to DALL-E 3 limit of 4000 chars
        if len(full_prompt) > 4000:
            full_prompt = full_prompt[:3997] + "..."

        # Determine effective size: per-call override > constructor default
        effective_size = size or self.size
        # DALL-E 2 only supports 1024x1024; clamp for safety
        if self.model == "dall-e-2" and effective_size != "1024x1024":
            effective_size = "1024x1024"

        self.last_call_cost = 0.0

        for attempt in range(1, self.max_retries + 1):
            try:
                log.info(
                    f"OpenAI DALL-E request (attempt {attempt}/{self.max_retries}, "
                    f"model={self.model}, size={effective_size})"
                )

                kwargs = {
                    "model": self.model,
                    "prompt": full_prompt,
                    "size": effective_size,
                    "n": 1,
                }
                if self.model == "dall-e-3":
                    kwargs["quality"] = self.quality
                    
                response = self.client.images.generate(**kwargs)
                
                image_data_obj = response.data[0]
                if getattr(image_data_obj, "url", None):
                    # Download the image from URL
                    img_data = httpx.get(image_data_obj.url).content
                    with open(output_path, 'wb') as handler:
                        handler.write(img_data)
                elif getattr(image_data_obj, "b64_json", None):
                    # Save base64 data directly
                    import base64
                    with open(output_path, 'wb') as handler:
                        handler.write(base64.b64decode(image_data_obj.b64_json))
                else:
                    raise ValueError("API returned neither a URL nor base64 data for the image.")

                # Calculate cost
                cost = self.PRICING.get(self.model, {}).get(self.quality, 0.040)
                if self.model == "dall-e-2":
                    cost = 0.020  # DALL-E 2 1024x1024 cost
                    
                self.last_call_cost = cost
                self._total_cost += cost
                
                return output_path

            except Exception as e:
                import openai
                
                # Check for model availability error
                if isinstance(e, openai.BadRequestError) and "does not exist" in str(e):
                    log.warning(f"Model {self.model} not available on this API tier/endpoint. Searching for fallbacks...")
                    try:
                        available = [m.id for m in self.client.models.list().data]
                        image_models = [m for m in available if 'dall' in m.lower() or 'image' in m.lower()]
                        if image_models:
                            # Prefer 'dall-e-2' if there, otherwise pick the first image model
                            self.model = "dall-e-2" if "dall-e-2" in image_models else image_models[-1]
                            log.info(f"Falling back to available image model: {self.model}")
                            if len(full_prompt) > 1000:
                                full_prompt = full_prompt[:997] + "..."
                            continue  # Retry immediately with the new model
                    except Exception as fallback_err:
                        log.warning(f"Failed to query models for fallback: {fallback_err}")
                if isinstance(e, (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError)):
                    delay = math.pow(2, attempt)
                    log.warning(f"OpenAI error: {e}. Retrying in {delay}s...")
                    time.sleep(delay)
                else:
                    # e.g., BadRequestError for safety system violation
                    log.error(f"OpenAI DALL-E failed: {e}")
                    raise

        raise RuntimeError("OpenAI image generation failed after maximum retries.")


class MockImage(ImageProvider):
    """Mock provider that generates local placeholder images using PIL."""

    def __init__(self, size: str = "1024x1024") -> None:
        super().__init__()
        try:
            w_str, h_str = size.split('x')
            self.width = int(w_str)
            self.height = int(h_str)
        except ValueError:
            self.width = 1024
            self.height = 1024

    def generate_image(
        self,
        prompt: str,
        output_path: Path,
        style_profile: str = "",
        size: str | None = None,
    ) -> Path:
        effective_w, effective_h = self.width, self.height
        if size:
            try:
                w_s, h_s = size.split('x')
                effective_w, effective_h = int(w_s), int(h_s)
            except ValueError:
                pass
        log.info(f"MockImage: generating {effective_w}x{effective_h} image")
        
        # Create a placeholder image at the requested dimensions
        img = Image.new('RGB', (effective_w, effective_h), color=(73, 109, 137))
        d = ImageDraw.Draw(img)

        # Add descriptive text so panels are visually distinguishable
        text = f"[{effective_w}x{effective_h}]\n\n"
        text += prompt[:120] + ("..." if len(prompt) > 120 else "")

        try:
            import textwrap
            wrapped_text = textwrap.fill(text, width=36)
            d.text((50, effective_h // 2 - 80), wrapped_text, fill=(255, 255, 0))
        except Exception:
            pass

        img.save(output_path)

        # Track what the cost *would* have been
        cost = OpenAIImage.PRICING["dall-e-3"]["standard"]
        self.last_call_cost = cost
        self._total_cost += cost

        return output_path


def create_image_provider(provider: str = "openai", **kwargs: Any) -> ImageProvider:
    """Factory for creating an image provider.

    Args:
        provider: ``'openai'`` or ``'mock'``.
        **kwargs: Provider-specific configuration.

    Returns:
        Configured ImageProvider instance.
    """
    provider_lower = provider.lower()
    if provider_lower == "mock":
        return MockImage(size=kwargs.get("size", "1024x1024"))
    elif provider_lower in ("openai", "dalle3"):
        return OpenAIImage(**kwargs)
    else:
        raise ValueError(f"Unknown image provider: {provider}")
