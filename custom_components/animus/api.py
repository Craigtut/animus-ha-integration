"""Animus API client.

Handles all HTTP communication with the Animus backend.
All endpoints route through the Home Assistant channel adapter:
  - /conversation for text routing through the heartbeat pipeline
  - /transcribe for speech-to-text via the channel's speech bridge
  - /synthesize for text-to-speech via the channel's speech bridge
  - /pair for credential exchange during setup

The channel adapter handles speech internally via the channel SDK's
transcribeAudio() and synthesizeText() methods. No direct backend
endpoints are used; everything goes through the channel layer.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections.abc import AsyncGenerator
from typing import Any

import aiohttp

_LOGGER = logging.getLogger(__name__)

CONVERSATION_TIMEOUT = 120
STT_TIMEOUT = 60
TTS_TIMEOUT = 30
CONNECT_TIMEOUT = 10


class AnimusApiError(Exception):
    """Base exception for Animus API errors."""


class AnimusConnectionError(AnimusApiError):
    """Raised when the connection to Animus fails."""


class AnimusAuthError(AnimusApiError):
    """Raised when authentication fails."""


class AnimusApiClient:
    """Client for communicating with an Animus instance."""

    def __init__(
        self,
        url: str,
        api_key: str,
        session: aiohttp.ClientSession,
    ) -> None:
        self._base_url = url.rstrip("/")
        self._api_key = api_key
        self._session = session

    @property
    def base_url(self) -> str:
        return self._base_url

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _audio_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
        }

    async def validate_connection(self) -> dict[str, Any]:
        """Validate that we can connect to the Animus HA channel.

        Calls the channel's health endpoint to confirm the HA channel
        adapter is installed, enabled, and reachable.
        """
        try:
            async with self._session.get(
                f"{self._base_url}/channels/home-assistant/health",
                headers=self._headers(),
                timeout=aiohttp.ClientTimeout(total=CONNECT_TIMEOUT),
            ) as resp:
                if resp.status == 401:
                    raise AnimusAuthError("Invalid API key")
                if resp.status == 403:
                    raise AnimusAuthError("API key does not have sufficient permissions")
                resp.raise_for_status()
                return await resp.json()
        except aiohttp.ClientConnectorError as err:
            raise AnimusConnectionError(
                f"Cannot connect to Animus at {self._base_url}: {err}"
            ) from err
        except aiohttp.ClientError as err:
            raise AnimusApiError(f"Unexpected error: {err}") from err

    async def get_speech_status(self) -> dict[str, Any]:
        """Get STT/TTS availability from the channel adapter."""
        try:
            async with self._session.get(
                f"{self._base_url}/channels/home-assistant/speech/status",
                headers=self._headers(),
                timeout=aiohttp.ClientTimeout(total=CONNECT_TIMEOUT),
            ) as resp:
                resp.raise_for_status()
                return await resp.json()
        except aiohttp.ClientError as err:
            _LOGGER.warning("Failed to get speech status: %s", err)
            return {"stt_available": False, "tts_available": False}

    async def get_voices(self) -> list[dict[str, Any]]:
        """Get available TTS voices from the channel adapter."""
        try:
            async with self._session.get(
                f"{self._base_url}/channels/home-assistant/speech/voices",
                headers=self._headers(),
                timeout=aiohttp.ClientTimeout(total=CONNECT_TIMEOUT),
            ) as resp:
                resp.raise_for_status()
                data = await resp.json()
                return data.get("voices", [])
        except aiohttp.ClientError as err:
            _LOGGER.warning("Failed to get voices: %s", err)
            return []

    async def converse(
        self,
        text: str,
        conversation_id: str | None = None,
        language: str = "en",
        device_id: str | None = None,
    ) -> dict[str, Any]:
        """Send a conversation message through the Animus heartbeat pipeline.

        This calls the Home Assistant channel route, which triggers the full
        agent pipeline (gather, thought, agentic loop, reflect, execute).
        """
        payload: dict[str, Any] = {
            "text": text,
            "language": language,
        }
        if conversation_id:
            payload["conversation_id"] = conversation_id
        if device_id:
            payload["device_id"] = device_id

        try:
            async with self._session.post(
                f"{self._base_url}/channels/home-assistant/conversation",
                headers=self._headers(),
                json=payload,
                timeout=aiohttp.ClientTimeout(total=CONVERSATION_TIMEOUT),
            ) as resp:
                if resp.status == 401:
                    raise AnimusAuthError("Invalid API key")
                resp.raise_for_status()
                return await resp.json()
        except asyncio.TimeoutError as err:
            raise AnimusApiError(
                "Conversation timed out (Animus may still be processing)"
            ) from err
        except aiohttp.ClientConnectorError as err:
            raise AnimusConnectionError(
                f"Cannot connect to Animus at {self._base_url}: {err}"
            ) from err
        except aiohttp.ClientError as err:
            raise AnimusApiError(f"Conversation failed: {err}") from err

    async def converse_stream(
        self,
        text: str,
        conversation_id: str | None = None,
        language: str = "en",
        device_id: str | None = None,
    ) -> AsyncGenerator[dict, None]:
        """Stream a conversation response via SSE.

        Yields dicts with keys:
          - {"type": "connected"} on connection
          - {"type": "token", "content": "..."} per token
          - {"type": "turn_complete", "turn_index": N, "content": "..."} per turn
          - {"type": "done"} when complete
          - {"type": "error", "error": "..."} on error
        """
        payload: dict[str, str] = {"text": text, "language": language}
        if conversation_id:
            payload["conversation_id"] = conversation_id
        if device_id:
            payload["device_id"] = device_id

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }

        try:
            async with self._session.post(
                f"{self._base_url}/channels/home-assistant/conversation",
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=300),
            ) as resp:
                if resp.status == 401:
                    raise AnimusAuthError("Invalid API key")
                resp.raise_for_status()

                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data: "):
                        continue
                    try:
                        data = json.loads(line[6:])
                    except json.JSONDecodeError:
                        continue
                    yield data
                    if data.get("type") == "done":
                        return
        except asyncio.TimeoutError as err:
            raise AnimusApiError("Conversation stream timed out") from err
        except aiohttp.ClientError as err:
            raise AnimusApiError(
                f"Connection error during streaming: {err}"
            ) from err

    async def transcribe(
        self,
        audio_data: bytes,
        sample_rate: int = 16000,
        channels: int = 1,
        bit_depth: int = 16,
        language: str | None = None,
    ) -> str:
        """Send audio to Animus for speech-to-text transcription.

        Routes through the HA channel adapter, which uses the channel
        SDK's transcribeAudio() to call the engine's speech service
        via IPC. Audio should be WAV (16-bit, 16kHz, mono).
        """
        headers = self._audio_headers()
        headers["Content-Type"] = "audio/wav"
        headers["X-Audio-Sample-Rate"] = str(sample_rate)
        headers["X-Audio-Channels"] = str(channels)
        headers["X-Audio-Bit-Depth"] = str(bit_depth)
        if language:
            headers["X-Audio-Language"] = language

        try:
            async with self._session.post(
                f"{self._base_url}/channels/home-assistant/speech/transcribe",
                headers=headers,
                data=audio_data,
                timeout=aiohttp.ClientTimeout(total=STT_TIMEOUT),
            ) as resp:
                if resp.status == 401:
                    raise AnimusAuthError("Invalid API key")
                resp.raise_for_status()
                data = await resp.json()
                return data.get("text", "")
        except asyncio.TimeoutError as err:
            raise AnimusApiError("Transcription timed out") from err
        except aiohttp.ClientConnectorError as err:
            raise AnimusConnectionError(
                f"Cannot connect to Animus at {self._base_url}: {err}"
            ) from err
        except aiohttp.ClientError as err:
            raise AnimusApiError(f"Transcription failed: {err}") from err

    async def synthesize(
        self,
        text: str,
        voice_id: str | None = None,
        speed: float = 1.0,
    ) -> bytes:
        """Send text to Animus for text-to-speech synthesis.

        Routes through the HA channel adapter, which uses the channel
        SDK's synthesizeText() to call the engine's speech service
        via IPC. Returns WAV audio bytes.
        """
        payload: dict[str, Any] = {
            "text": text,
            "speed": speed,
        }
        if voice_id:
            payload["voice_id"] = voice_id

        try:
            async with self._session.post(
                f"{self._base_url}/channels/home-assistant/speech/synthesize",
                headers=self._headers(),
                json=payload,
                timeout=aiohttp.ClientTimeout(total=TTS_TIMEOUT),
            ) as resp:
                if resp.status == 401:
                    raise AnimusAuthError("Invalid API key")
                resp.raise_for_status()
                data = await resp.json()
                return base64.b64decode(data["audio_base64"])
        except asyncio.TimeoutError as err:
            raise AnimusApiError("Speech synthesis timed out") from err
        except aiohttp.ClientConnectorError as err:
            raise AnimusConnectionError(
                f"Cannot connect to Animus at {self._base_url}: {err}"
            ) from err
        except aiohttp.ClientError as err:
            raise AnimusApiError(f"Speech synthesis failed: {err}") from err

    async def synthesize_stream(
        self,
        text: str,
        voice_id: str | None = None,
        speed: float = 1.0,
    ) -> AsyncGenerator[bytes, None]:
        """Stream TTS audio from Animus as chunked PCM.

        Calls the direct streaming endpoint (bypasses channel IPC) for
        low-latency chunked audio. Yields raw Int16LE PCM chunks at
        24kHz mono after skipping the 8-byte binary header.
        """
        payload: dict[str, Any] = {"text": text}
        if voice_id:
            payload["voice_id"] = voice_id
        if speed != 1.0:
            payload["speed"] = speed

        try:
            async with self._session.post(
                f"{self._base_url}/api/speech/synthesize-stream",
                headers=self._headers(),
                json=payload,
                timeout=aiohttp.ClientTimeout(total=TTS_TIMEOUT),
            ) as resp:
                if resp.status == 401:
                    raise AnimusAuthError("Invalid API key")
                resp.raise_for_status()

                # Skip 8-byte binary header (sampleRate u32le + reserved u32le)
                header = await resp.content.readexactly(8)
                _sample_rate = int.from_bytes(header[:4], "little")

                async for chunk in resp.content.iter_any():
                    if chunk:
                        yield chunk
        except asyncio.TimeoutError as err:
            raise AnimusApiError("Streaming synthesis timed out") from err
        except aiohttp.ClientConnectorError as err:
            raise AnimusConnectionError(
                f"Cannot connect to Animus at {self._base_url}: {err}"
            ) from err
        except aiohttp.ClientError as err:
            raise AnimusApiError(f"Streaming synthesis failed: {err}") from err

    async def pair(
        self,
        pairing_code: str,
        ha_url: str,
        ha_token: str,
    ) -> dict[str, Any]:
        """Exchange credentials with Animus via pairing code.

        Sends the pairing code (from Animus UI) along with HA's URL and
        auto-generated access token. Returns an API key for this integration.
        """
        try:
            async with self._session.post(
                f"{self._base_url}/channels/home-assistant/pair",
                headers={"Content-Type": "application/json"},
                json={
                    "pairing_code": pairing_code,
                    "ha_url": ha_url,
                    "ha_token": ha_token,
                },
                timeout=aiohttp.ClientTimeout(total=CONNECT_TIMEOUT),
            ) as resp:
                if resp.status == 403:
                    raise AnimusAuthError("Invalid pairing code")
                resp.raise_for_status()
                return await resp.json()
        except aiohttp.ClientConnectorError as err:
            raise AnimusConnectionError(
                f"Cannot connect to Animus at {self._base_url}: {err}"
            ) from err
        except aiohttp.ClientError as err:
            raise AnimusApiError(f"Pairing failed: {err}") from err
