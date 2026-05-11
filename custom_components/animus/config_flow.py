"""Config flow for Animus integration."""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

import aiohttp
import voluptuous as vol

from homeassistant.config_entries import ConfigEntry, ConfigFlow, OptionsFlow
from homeassistant.core import callback
from homeassistant.data_entry_flow import FlowResult
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.network import get_url

from .api import AnimusApiClient, AnimusApiError, AnimusAuthError, AnimusConnectionError
from .const import (
    CONF_API_KEY,
    CONF_PAIRING_CODE,
    CONF_SATELLITE_ENTITY,
    CONF_URL,
    DEFAULT_PORT,
    DOMAIN,
)

_LOGGER = logging.getLogger(__name__)


class AnimusConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for Animus."""

    VERSION = 1

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> FlowResult:
        """Handle the initial step: enter Animus URL and pairing code."""
        errors: dict[str, str] = {}

        if user_input is not None:
            url = user_input[CONF_URL].rstrip("/")
            pairing_code = user_input[CONF_PAIRING_CODE].strip().upper()

            session = async_get_clientsession(self.hass)
            client = AnimusApiClient(url, "", session)

            try:
                ha_url = get_url(self.hass, prefer_external=False)
                ha_token = await self._create_access_token()

                result = await client.pair(
                    pairing_code=pairing_code,
                    ha_url=ha_url,
                    ha_token=ha_token,
                )
            except AnimusConnectionError:
                errors["base"] = "cannot_connect"
            except AnimusAuthError:
                errors[CONF_PAIRING_CODE] = "invalid_auth"
            except AnimusApiError:
                errors["base"] = "pairing_failed"
            except Exception:
                _LOGGER.exception("Unexpected error during pairing")
                errors["base"] = "unknown"
            else:
                api_key = result["api_key"]

                await self.async_set_unique_id(f"animus_{url}")
                self._abort_if_unique_id_configured()

                return self.async_create_entry(
                    title="Animus",
                    data={
                        CONF_URL: url,
                        CONF_API_KEY: api_key,
                    },
                    options={},
                )

        return self.async_show_form(
            step_id="user",
            data_schema=vol.Schema(
                {
                    vol.Required(
                        CONF_URL,
                        default=f"http://localhost:{DEFAULT_PORT}",
                    ): str,
                    vol.Required(CONF_PAIRING_CODE): str,
                }
            ),
            errors=errors,
        )

    async def _create_access_token(self) -> str:
        """Create a long-lived access token for the Animus integration."""
        owner = await self.hass.auth.async_get_owner()
        if owner is None:
            raise AnimusApiError("No owner user found in Home Assistant")

        # Reuse existing token if one was created by a previous attempt
        for token in owner.refresh_tokens.values():
            if token.client_name == "Animus Integration":
                return self.hass.auth.async_create_access_token(token)

        refresh_token = await self.hass.auth.async_create_refresh_token(
            owner,
            client_name="Animus Integration",
            token_type="long_lived_access_token",
            access_token_expiration=timedelta(days=3650),
        )
        return self.hass.auth.async_create_access_token(refresh_token)

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> AnimusOptionsFlow:
        """Get the options flow handler."""
        return AnimusOptionsFlow(config_entry)


class AnimusOptionsFlow(OptionsFlow):
    """Handle options for Animus."""

    def __init__(self, config_entry: ConfigEntry) -> None:
        self._config_entry = config_entry

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> FlowResult:
        """Manage integration options."""
        if user_input is not None:
            return self.async_create_entry(title="", data=user_input)

        satellite_entities = self._get_satellite_entities()
        current = self._config_entry.options

        schema_fields: dict[Any, Any] = {}

        if satellite_entities:
            schema_fields[
                vol.Optional(
                    CONF_SATELLITE_ENTITY,
                    default=current.get(CONF_SATELLITE_ENTITY, ""),
                )
            ] = vol.In({"": "(None)", **satellite_entities})

        if not schema_fields:
            return self.async_create_entry(title="", data=current)

        return self.async_show_form(
            step_id="init",
            data_schema=vol.Schema(schema_fields),
        )

    def _get_satellite_entities(self) -> dict[str, str]:
        """Discover assist_satellite entities for announcement targeting."""
        entities: dict[str, str] = {}
        for state in self.hass.states.async_all("assist_satellite"):
            name = state.attributes.get("friendly_name", state.entity_id)
            entities[state.entity_id] = name
        return entities
