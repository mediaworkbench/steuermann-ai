"""Vision model image analysis tool."""

import asyncio

import httpx
import structlog
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from universal_agentic_framework.tools.vision_utils import (
    afetch_image_url,
    fetch_image_url,
    _build_data_url,
    _build_request_payload,
    _load_vision_api_config,
    _resolve_local_image,
)

logger = structlog.get_logger()

_DEFAULT_PROMPT = "Describe this image in detail."


class AnalyzeImageInput(BaseModel):
    """Input for image analysis."""

    image_source: str = Field(
        description="Image URL (http/https) or absolute local file path from an uploaded attachment.",
    )
    prompt: str = Field(
        default=_DEFAULT_PROMPT,
        description="What to analyze or look for in the image.",
    )


class AnalyzeImageTool(BaseTool):
    """Analyze images using the configured vision model."""

    name: str = "analyze_image_tool"
    description: str = (
        "Analyze an image using the vision model. "
        "Accepts an image URL (http/https) or a local file path from an uploaded attachment. "
        "Use when the user asks to describe, identify, read text from, or interpret an image."
    )
    args_schema: type[BaseModel] = AnalyzeImageInput

    attachments_base_dir: str = "/tmp/steuermann-ai/chat-workspaces"
    max_image_bytes: int = 10 * 1024 * 1024

    def _run(
        self,
        image_source: str,
        prompt: str = _DEFAULT_PROMPT,
        **kwargs,
    ) -> str:
        """Analyze an image synchronously."""
        try:
            api_base, model_id, temperature, api_key = _load_vision_api_config()
            if not api_base:
                return "Error: Vision model api_base is not configured."

            if image_source.startswith(("http://", "https://")):
                with httpx.Client(timeout=30.0) as client:
                    image_bytes, mime_type = fetch_image_url(client, image_source, self.max_image_bytes)
            else:
                image_bytes, mime_type = _resolve_local_image(image_source, self.attachments_base_dir)

            if len(image_bytes) > self.max_image_bytes:
                return f"Error: Image is too large ({len(image_bytes):,} bytes; limit is {self.max_image_bytes:,} bytes)."

            data_url = _build_data_url(image_bytes, mime_type)
            payload = _build_request_payload(model_id, temperature, prompt, data_url, max_tokens=2048)

            with httpx.Client(timeout=120.0) as client:
                resp = client.post(
                    f"{api_base}/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {api_key or 'no-key'}"},
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]

        except Exception as exc:
            logger.error("analyze_image_tool failed", error=str(exc), image_source=image_source)
            return f"Error analyzing image: {exc}"

    async def _arun(
        self,
        image_source: str,
        prompt: str = _DEFAULT_PROMPT,
        **kwargs,
    ) -> str:
        """Analyze an image asynchronously."""
        try:
            api_base, model_id, temperature, api_key = _load_vision_api_config()
            if not api_base:
                return "Error: Vision model api_base is not configured."

            if image_source.startswith(("http://", "https://")):
                async with httpx.AsyncClient(timeout=30.0) as client:
                    image_bytes, mime_type = await afetch_image_url(client, image_source, self.max_image_bytes)
            else:
                image_bytes, mime_type = _resolve_local_image(image_source, self.attachments_base_dir)

            if len(image_bytes) > self.max_image_bytes:
                return f"Error: Image is too large ({len(image_bytes):,} bytes; limit is {self.max_image_bytes:,} bytes)."

            data_url = await asyncio.to_thread(_build_data_url, image_bytes, mime_type)
            payload = _build_request_payload(model_id, temperature, prompt, data_url, max_tokens=2048)

            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(
                    f"{api_base}/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {api_key or 'no-key'}"},
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]

        except Exception as exc:
            logger.error("analyze_image_tool failed", error=str(exc), image_source=image_source)
            return f"Error analyzing image: {exc}"
