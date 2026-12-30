"""The main high-level client for the Bedrock AgentCore Identity service."""

import asyncio
import logging
import time
import uuid
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Literal, Optional, Union

import boto3
from pydantic import BaseModel

from bedrock_agentcore._utils.endpoints import (
    CP_ENDPOINT_OVERRIDE,
    DP_ENDPOINT_OVERRIDE,
)
from bedrock_agentcore._utils.snake_case import accept_snake_case_kwargs


class TokenPoller(ABC):
    """Abstract base class for token polling implementations."""

    @abstractmethod
    async def poll_for_token(self) -> str:
        """Poll for a token and return it when available."""
        raise NotImplementedError


# Default configuration for the polling mechanism
DEFAULT_POLLING_INTERVAL_SECONDS = 5
DEFAULT_POLLING_TIMEOUT_SECONDS = 600


class _DefaultApiTokenPoller(TokenPoller):
    """Default implementation of token polling."""

    def __init__(self, auth_url: str, func: Callable[[], str | None]):
        """Initialize the token poller with auth URL and polling function."""
        self.auth_url = auth_url
        self.polling_func = func
        self.logger = logging.getLogger("bedrock_agentcore.default_token_poller")
        self.logger.setLevel("INFO")
        if not self.logger.handlers:
            self.logger.addHandler(logging.StreamHandler())

    async def poll_for_token(self) -> str:
        """Poll for a token until it becomes available or timeout occurs."""
        start_time = time.time()
        while time.time() - start_time < DEFAULT_POLLING_TIMEOUT_SECONDS:
            await asyncio.sleep(DEFAULT_POLLING_INTERVAL_SECONDS)

            self.logger.info("Polling for token for authorization url: %s", self.auth_url)
            resp = self.polling_func()
            if resp is not None:
                self.logger.info("Token is ready")
                return resp

        raise asyncio.TimeoutError(
            f"Polling timed out after {DEFAULT_POLLING_TIMEOUT_SECONDS} seconds. "
            + "User may not have completed authorization."
        )


class UserTokenIdentifier(BaseModel):
    """The OAuth2.0 token issued by the user's identity provider."""

    user_token: str


class UserIdIdentifier(BaseModel):
    """The ID of the user for whom you have retrieved a workload access token for."""

    user_id: str


class IdentityClient:
    """A high-level client for Bedrock AgentCore Identity."""

    def __init__(self, region: str):
        """Initialize the identity client with the specified region."""
        self.region = region
        cp_kwargs: dict = {"region_name": region}
        if CP_ENDPOINT_OVERRIDE:
            cp_kwargs["endpoint_url"] = CP_ENDPOINT_OVERRIDE
        self.cp_client = boto3.client("bedrock-agentcore-control", **cp_kwargs)
        dp_kwargs: dict = {"region_name": region}
        if DP_ENDPOINT_OVERRIDE:
            dp_kwargs["endpoint_url"] = DP_ENDPOINT_OVERRIDE
        self.dp_client = boto3.client("bedrock-agentcore", **dp_kwargs)
        self.logger = logging.getLogger("bedrock_agentcore.identity_client")

    # Pass-through
    # -------------------------------------------------------------------------
    _ALLOWED_CP_METHODS = {
        # OAuth2 credential provider CRUD
        "get_oauth2_credential_provider",
        "list_oauth2_credential_providers",
        "update_oauth2_credential_provider",
        "delete_oauth2_credential_provider",
        # API key credential provider CRUD
        "get_api_key_credential_provider",
        "list_api_key_credential_providers",
        "delete_api_key_credential_provider",
    }

    _ALLOWED_DP_METHODS = {
        "get_resource_oauth2_token",
        "get_resource_api_key",
        "get_workload_access_token_for_jwt",
        "get_workload_access_token_for_user_id",
    }

    def __getattr__(self, name: str):
        """Dynamically forward allowlisted method calls to the appropriate boto3 client."""
        if name in self._ALLOWED_DP_METHODS and hasattr(self.dp_client, name):
            method = getattr(self.dp_client, name)
            return accept_snake_case_kwargs(method)

        if name in self._ALLOWED_CP_METHODS and hasattr(self.cp_client, name):
            method = getattr(self.cp_client, name)
            return accept_snake_case_kwargs(method)

        raise AttributeError(
            f"'{self.__class__.__name__}' object has no attribute '{name}'. "
            f"Method not found on data plane or control plane client. "
            f"Available methods can be found in the boto3 documentation for "
            f"'bedrock-agentcore' and 'bedrock-agentcore-control' services."
        )

    def create_oauth2_credential_provider(self, req):
        """Create an OAuth2 credential provider."""
        self.logger.info("Creating OAuth2 credential provider...")
        return self.cp_client.create_oauth2_credential_provider(**req)

    def create_api_key_credential_provider(self, req):
        """Create an API key credential provider."""
        self.logger.info("Creating API key credential provider...")
        return self.cp_client.create_api_key_credential_provider(**req)

    def get_workload_access_token(
        self, workload_name: str, user_token: Optional[str] = None, user_id: Optional[str] = None
    ) -> Dict:
        """Get a workload access token using workload name and optionally user token."""
        if user_token:
            if user_id is not None:
                self.logger.warning("Both user token and user id are supplied, using user token")
            self.logger.info("Getting workload access token for JWT...")
            resp = self.dp_client.get_workload_access_token_for_jwt(workloadName=workload_name, userToken=user_token)
        elif user_id:
            self.logger.info("Getting workload access token for user id...")
            resp = self.dp_client.get_workload_access_token_for_user_id(workloadName=workload_name, userId=user_id)
        else:
            self.logger.info("Getting workload access token...")
            resp = self.dp_client.get_workload_access_token(workloadName=workload_name)

        self.logger.info("Successfully retrieved workload access token")
        return resp

    def create_workload_identity(
        self, name: Optional[str] = None, allowed_resource_oauth_2_return_urls: Optional[list[str]] = None
    ) -> Dict:
        """Create workload identity with optional name."""
        self.logger.info("Creating workload identity...")
        if not name:
            name = f"workload-{uuid.uuid4().hex[:8]}"
        return self.cp_client.create_workload_identity(
            name=name, allowedResourceOauth2ReturnUrls=allowed_resource_oauth_2_return_urls or []
        )

    def update_workload_identity(self, name: str, allowed_resource_oauth_2_return_urls: list[str]) -> Dict:
        """Update an existing workload identity with allowed resource OAuth2 callback urls."""
        self.logger.info(
            "Updating workload identity '%s' with callback urls: %s", name, allowed_resource_oauth_2_return_urls
        )
        return self.cp_client.update_workload_identity(
            name=name, allowedResourceOauth2ReturnUrls=allowed_resource_oauth_2_return_urls
        )

    def get_workload_identity(self, name: str) -> Dict:
        """Retrieves information about a workload identity."""
        self.logger.info("Fetching workload identity '%s'", name)
        return self.cp_client.get_workload_identity(name=name)

    def complete_resource_token_auth(
        self,
        session_uri: str,
        user_identifier: Union[UserTokenIdentifier, UserIdIdentifier],
        completion_code: Optional[str] = None,
    ):
        """Confirms the user authentication session for obtaining OAuth2.0 tokens for a resource.

        Args:
            session_uri: The authentication session to complete.
            user_identifier: The user the session belongs to.
            completion_code: Single-use code appended to the authorization redirect. Passing it
                back proves the caller received that redirect. Sensitive: never log or persist it.
                Requires botocore >= 1.45.10, which added the member to the service model.
        """
        self.logger.info("Completing 3LO OAuth2 flow...")

        user_identifier_value = {}
        if isinstance(user_identifier, UserIdIdentifier):
            user_identifier_value["userId"] = user_identifier.user_id
        elif isinstance(user_identifier, UserTokenIdentifier):
            user_identifier_value["userToken"] = user_identifier.user_token
        else:
            raise ValueError(f"Unexpected UserIdentifier: {user_identifier}")

        kwargs = {"userIdentifier": user_identifier_value, "sessionUri": session_uri}
        if completion_code is not None:
            kwargs["completionCode"] = completion_code

        return self.dp_client.complete_resource_token_auth(**kwargs)

    async def get_token(
        self,
        *,
        provider_name: str,
        scopes: Optional[List[str]] = None,
        resources: Optional[List[str]] = None,
        audiences: Optional[List[str]] = None,
        agent_identity_token: str,
        on_auth_url: Optional[Callable[[str], Any]] = None,
        auth_flow: Literal["M2M", "USER_FEDERATION", "ON_BEHALF_OF_TOKEN_EXCHANGE"],
        callback_url: Optional[str] = None,
        force_authentication: bool = False,
        token_poller: Optional[TokenPoller] = None,
        custom_state: Optional[str] = None,
        custom_parameters: Optional[Dict[str, str]] = None,
    ) -> str:
        """Get an OAuth2 access token for the specified provider.

        Args:
            provider_name: The credential provider name
            scopes: Optional list of OAuth2 scopes to request
            resources: Optional list of OAuth2 resources to request
            audiences: Optional list of OAuth2 audiences to request
            agent_identity_token: Agent identity token for authentication
            on_auth_url: Callback for handling authorization URLs
            auth_flow: Authentication flow type ("M2M" or "USER_FEDERATION" or "ON_BEHALF_OF_TOKEN_EXCHANGE")
            callback_url: OAuth2 callback URL (must be pre-registered)
            force_authentication: Force re-authentication even if token exists in the token vault
            token_poller: Custom token poller implementation
            custom_state: A state that allows applications to verify the validity of callbacks to callback_url
            custom_parameters: A map of custom parameters to include in authorization request to the credential provider
                               Note: these parameters are in addition to standard OAuth 2.0 flow parameters

        Returns:
            The access token string

        Raises:
            RequiresUserConsentException: When user consent is needed
            Various other exceptions for error conditions
        """
        self.logger.info("Getting OAuth2 token...")

        # Build parameters
        req = {
            "resourceCredentialProviderName": provider_name,
            "scopes": scopes,
            "oauth2Flow": auth_flow,
            "workloadIdentityToken": agent_identity_token,
        }

        # Add optional parameters
        if resources:
            req["resources"] = resources
        if audiences:
            req["audiences"] = audiences
        if callback_url:
            req["resourceOauth2ReturnUrl"] = callback_url
        if force_authentication:
            req["forceAuthentication"] = force_authentication
        if custom_state:
            req["customState"] = custom_state
        if custom_parameters:
            req["customParameters"] = custom_parameters

        response = self.dp_client.get_resource_oauth2_token(**req)

        # If we got a token directly, return it
        if "accessToken" in response:
            return response["accessToken"]

        # If we got an authorization URL, handle the OAuth flow
        if "authorizationUrl" in response:
            auth_url = response["authorizationUrl"]
            # Notify about the auth URL if callback provided
            if on_auth_url:
                if asyncio.iscoroutinefunction(on_auth_url):
                    await on_auth_url(auth_url)
                else:
                    on_auth_url(auth_url)

            # only the initial request should have force authentication
            if force_authentication:
                req["forceAuthentication"] = False

            if "sessionUri" in response:
                req["sessionUri"] = response["sessionUri"]

            # Poll for the token
            active_poller = token_poller or _DefaultApiTokenPoller(
                auth_url, lambda: self.dp_client.get_resource_oauth2_token(**req).get("accessToken", None)
            )
            return await active_poller.poll_for_token()

        raise RuntimeError("Identity service did not return a token or an authorization URL.")

    async def get_api_key(self, *, provider_name: str, agent_identity_token: str) -> str:
        """Programmatically retrieves an API key from the Identity service."""
        self.logger.info("Getting API key...")
        req = {"resourceCredentialProviderName": provider_name, "workloadIdentityToken": agent_identity_token}

        return self.dp_client.get_resource_api_key(**req)["apiKey"]

    def create_payment_credential_provider(
        self, name: str, credential_provider_vendor: str, provider_configuration_input: Dict
    ) -> Dict:
        """Create a payment credential provider.

        Args:
            name: Unique name for the payment credential provider
            credential_provider_vendor: The vendor type (e.g., CoinbaseCDP, StripePrivy)
            provider_configuration_input: Configuration specific to the vendor, including API credentials

        Returns:
            Response containing the created payment credential provider details

        Raises:
            botocore.exceptions.ClientError: If the service request fails (e.g., permission denied,
                invalid configuration, resource already exists)
        """
        self.logger.info(
            "Creating payment credential provider '%s' for vendor '%s'...",
            name,
            credential_provider_vendor,
        )
        return self.cp_client.create_payment_credential_provider(
            name=name,
            credentialProviderVendor=credential_provider_vendor,
            providerConfigurationInput=provider_configuration_input,
        )

    def update_payment_credential_provider(
        self, name: str, credential_provider_vendor: str, provider_configuration_input: Dict
    ) -> Dict:
        """Update an existing payment credential provider.

        Args:
            name: Name of the payment credential provider to update
            credential_provider_vendor: The vendor type (e.g., CoinbaseCDP, StripePrivy)
            provider_configuration_input: Updated configuration specific to the vendor

        Returns:
            Response containing the updated payment credential provider details

        Raises:
            botocore.exceptions.ClientError: If the service request fails (e.g., provider not found,
                permission denied, invalid configuration)
        """
        self.logger.info(
            "Updating payment credential provider '%s' for vendor '%s'...",
            name,
            credential_provider_vendor,
        )
        return self.cp_client.update_payment_credential_provider(
            name=name,
            credentialProviderVendor=credential_provider_vendor,
            providerConfigurationInput=provider_configuration_input,
        )

    def delete_payment_credential_provider(self, name: str) -> Dict:
        """Delete a payment credential provider.

        Args:
            name: Name of the payment credential provider to delete

        Returns:
            Response confirming the deletion

        Raises:
            botocore.exceptions.ClientError: If the service request fails (e.g., provider not found,
                permission denied)
        """
        self.logger.info("Deleting payment credential provider '%s'...", name)
        return self.cp_client.delete_payment_credential_provider(name=name)

    def get_payment_credential_provider(self, name: str) -> Dict:
        """Retrieve information about a payment credential provider.

        Args:
            name: Name of the payment credential provider to retrieve

        Returns:
            Response containing the payment credential provider details

        Raises:
            botocore.exceptions.ClientError: If the service request fails (e.g., provider not found,
                permission denied)
        """
        self.logger.info("Fetching payment credential provider '%s'...", name)
        return self.cp_client.get_payment_credential_provider(name=name)

    def list_payment_credential_providers(
        self, next_token: Optional[str] = None, max_results: Optional[int] = None
    ) -> Dict:
        """List all payment credential providers.

        Args:
            next_token: Token for pagination to retrieve the next set of results
            max_results: Maximum number of results to return (1-20)

        Returns:
            Response containing a list of payment credential providers

        Raises:
            ValueError: If max_results is not in the valid range (1-20)
            botocore.exceptions.ClientError: If the service request fails (e.g., permission denied,
                service unavailable)
        """
        if max_results is not None and (max_results < 1 or max_results > 20):
            raise ValueError(f"max_results must be between 1 and 20, got: {max_results}")

        self.logger.info("Listing payment credential providers...")
        req = {}
        if next_token is not None:
            req["nextToken"] = next_token
        if max_results is not None:
            req["maxResults"] = max_results
        return self.cp_client.list_payment_credential_providers(**req)
