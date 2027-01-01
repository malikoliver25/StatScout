"""
Authentication - JWT/OAuth2/API Key authentication.
"""
import asyncio
import hashlib
import hmac
import json
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Callable, Awaitable
from enum import Enum
import jwt
import hashlib
import secrets


class AuthType(str, Enum):
    JWT = "jwt"
    API_KEY = "api_key"
    OAUTH2 = "oauth2"
    BASIC = "basic"
    BEARER = "bearer"


class AuthResult:
    """Authentication result."""
    
    def __init__(self, success: bool, user_id: str = "", error: str = "", 
                 token: str = "", payload: Dict = None, roles: List[str] = None):
        self.success = success
        self.user_id = user_id
        self.error = error
        self.token = token
        self.payload = payload or {}
        self.roles = roles or []


class AuthProvider(ABC):
    """Abstract authentication provider."""
    
    @abstractmethod
    async def authenticate(self, credentials: Dict) -> AuthResult:
        pass
    
    @abstractmethod
    async def validate_token(self, token: str) -> AuthResult:
        pass
    
    @abstractmethod
    async def refresh_token(self, refresh_token: str) -> AuthResult:
        pass
    
    @abstractmethod
    async def revoke_token(self, token: str) -> bool:
        pass


class JWTAuth:
    """JWT-based authentication."""
    
    def __init__(self, secret_key: str, algorithm: str = "HS256", 
                 access_token_expiry: int = 3600,  # 1 hour
                 refresh_token_expiry: int = 86400 * 7):  # 7 days
        self.secret_key = secret_key
        self.algorithm = algorithm
        self.access_token_expiry = access_token_expiry
        self.refresh_token_expiry = refresh_token_expiry
        self._revoked_tokens: set = set()
    
    def create_access_token(self, user_id: str, roles: List[str] = None, 
                           extra_claims: Dict = None) -> str:
        """Create access token."""
        payload = {
            "sub": user_id,
            "iat": datetime.utcnow(),
            "exp": datetime.utcnow() + timedelta(seconds=self.access_token_expiry),
            "type": "access",
            "roles": roles or [],
        }
        if extra_claims:
            payload.update(extra_claims)
        
        return jwt.encode(payload, self.secret_key, algorithm=self.algorithm)
    
    def create_refresh_token(self, user_id: str) -> str:
        """Create refresh token."""
        payload = {
            "sub": user_id,
            "iat": datetime.utcnow(),
            "exp": datetime.utcnow() + timedelta(seconds=self.refresh_token_expiry),
            "type": "refresh",
        }
        return jwt.encode(payload, self.secret_key, algorithm=self.algorithm)
    
    def create_token_pair(self, user_id: str, roles: List[str] = None) -> Dict[str, str]:
        """Create access and refresh token pair."""
        return {
            "access_token": self.create_access_token(user_id, roles),
            "refresh_token": self.create_refresh_token(user_id),
            "token_type": "bearer",
            "expires_in": self.access_token_expiry,
        }
    
    def decode_token(self, token: str) -> Optional[Dict]:
        """Decode and validate token."""
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=[self.algorithm])
            
            # Check if revoked
            if token in self._revoked_tokens:
                return None
            
            return payload
        except jwt.ExpiredSignatureError:
            return None
        except jwt.InvalidTokenError:
            return None
    
    def validate_token(self, token: str) -> AuthResult:
        """Validate token and return auth result."""
        payload = self.decode_token(token)
        if not payload:
            return AuthResult(success=False, error="Invalid or expired token")
        
        return AuthResult(
            success=True,
            user_id=payload.get("sub", ""),
            payload=payload,
            roles=payload.get("roles", []),
        )
    
    def refresh_access_token(self, refresh_token: str) -> AuthResult:
        """Refresh access token using refresh token."""
        payload = self.decode_token(refresh_token)
        if not payload or payload.get("type") != "refresh":
            return AuthResult(success=False, error="Invalid refresh token")
        
        user_id = payload.get("sub", "")
        if not user_id:
            return AuthResult(success=False, error="Invalid refresh token")
        
        # Create new token pair
        tokens = self.create_token_pair(payload.get("sub", ""), 
                                       payload.get("roles", []))
        
        return AuthResult(
            success=True,
            user_id=payload.get("sub", ""),
            token=tokens["access_token"],
            payload={"access_token": tokens["access_token"], 
                    "refresh_token": tokens["refresh_token"]},
        )
    
    def revoke_token(self, token: str) -> bool:
        """Revoke a token."""
        self._revoked_tokens.add(token)
        return True
    
    def is_revoked(self, token: str) -> bool:
        return token in self._revoked_tokens


class APIKeyAuth:
    """API Key authentication."""
    
    def __init__(self, key_prefix: str = "sk_", key_length: int = 32):
        self.key_prefix = key_prefix
        self.key_length = key_length
        self._api_keys: Dict[str, Dict] = {}  # key_hash -> {user_id, roles, created_at, last_used}
    
    def generate_key(self, user_id: str, roles: List[str] = None, 
                    description: str = "", expires_days: int = None) -> str:
        """Generate a new API key."""
        key = f"{self.key_prefix}{secrets.token_urlsafe(32)}"
        key_hash = hashlib.sha256(key.encode()).hexdigest()
        
        self._api_keys[key_hash] = {
            "user_id": user_id,
            "roles": roles or [],
            "description": description,
            "created_at": datetime.utcnow(),
            "expires_at": datetime.utcnow() + timedelta(days=365) if expires_days else None,
            "last_used": None,
            "active": True,
        }
        
        return key
    
    def validate_key(self, api_key: str) -> AuthResult:
        """Validate API key."""
        key_hash = hashlib.sha256(api_key.encode()).hexdigest()
        
        key_data = self._api_keys.get(key_hash)
        if not key_data:
            return AuthResult(success=False, error="Invalid API key")
        
        if not key_data.get("active", True):
            return AuthResult(success=False, error="API key disabled")
        
        # Check expiry
        if key_data.get("expires_at") and datetime.utcnow() > key_data["expires_at"]:
            return AuthResult(success=False, error="API key expired")
        
        # Update last used
        self._api_keys[key]["last_used"] = datetime.utcnow()
        
        return AuthResult(
            success=True,
            user_id=key_data["user_id"],
            roles=key_data.get("roles", []),
            payload={"key_hash": hashlib.sha256(key.encode()).hexdigest()},
        )
    
    def revoke_key(self, api_key: str) -> bool:
        """Revoke an API key."""
        key_hash = hashlib.sha256(api_key.encode()).hexdigest()
        if key_hash in self._api_keys:
            self._api_keys[key_hash]["active"] = False
            return True
        return False
    
    def list_keys(self, user_id: str = None) -> List[Dict]:
        """List API keys."""
        keys = []
        for key_hash, data in self._api_keys.items():
            if user_id and data["user_id"] != user_id:
                continue
            keys.append({
                "key_prefix": data.get("description", "")[:8],
                "created_at": data["created_at"].isoformat(),
                "expires_at": data["expires_at"].isoformat() if data.get("expires_at") else None,
                "last_used": data["last_used"].isoformat() if data.get("last_used") else None,
                "active": data.get("active", True),
            })
        return keys


class OAuth2Auth:
    """OAuth2 authentication provider."""
    
    def __init__(self, client_id: str, client_secret: str, 
                 authorization_url: str, token_url: str,
                 redirect_uri: str, scopes: List[str] = None):
        self.client_id = client_id
        self.client_secret = client_secret
        self.authorization_url = authorization_url
        self.token_url = token_url
        self.redirect_uri = redirect_uri
        self.scopes = scopes or []
        self._state_store: Dict[str, Dict] = {}  # state -> {user_id, pkce_verifier}
    
    def get_authorization_url(self, state: str = None, 
                             pkce: bool = True) -> str:
        """Generate OAuth2 authorization URL."""
        import urllib.parse
        
        state = state or secrets.token_urlsafe(32)
        params = {
            "response_type": "code",
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "scope": " ".join(self.scopes),
            "state": state,
        }
        
        # PKCE
        if pkce:
            code_verifier = secrets.token_urlsafe(32)
            code_challenge = hashlib.sha256(code_verifier.encode()).digest()
            code_challenge = base64.urlsafe_b64encode(code_challenge).decode().rstrip("=")
            params["code_challenge"] = code_challenge
            params["code_challenge_method"] = "S256"
            self._state_store[state] = {"pkce_verifier": code_verifier}
        
        return f"{self.authorization_url}?{urllib.parse.urlencode(params)}"
    
    async def exchange_code(self, code: str, state: str) -> AuthResult:
        """Exchange authorization code for tokens."""
        import aiohttp
        
        # Verify state
        if state not in self._state_store:
            return AuthResult(success=False, error="Invalid state")
        
        state_data = self._state_store.pop(state)
        
        # Exchange code for tokens
        data = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self.redirect_uri,
            "client_id": self.client_id,
            "client_secret": self.client_secret,
        }
        
        # Add PKCE verifier if used
        if "pkce_verifier" in state_data:
            data["code_verifier"] = state_data["pkce_verifier"]
        
        import aiohttp
        async with aiohttp.ClientSession() as session:
            async with session.post(self.token_url, data=data) as resp:
                if resp.status != 200:
                    return AuthResult(success=False, error="Token exchange failed")
                
                token_data = await resp.json()
                
                # Validate ID token if present
                id_token = token_data.get("id_token")
                if id_token:
                    # Would validate ID token here
                    pass
                
                return AuthResult(
                    success=True,
                    token=token_data.get("access_token", ""),
                    payload=token_data,
                )
    
    async def refresh_token(self, refresh_token: str) -> AuthResult:
        """Refresh access token."""
        data = {
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "client_id": self.client_id,
            "client_secret": self.client_secret,
        }
        
        import aiohttp
        async with aiohttp.ClientSession() as session:
            async with session.post(self.token_url, data=data) as resp:
                if resp.status != 200:
                    return AuthResult(success=False, error="Token refresh failed")
                
                token_data = await resp.json()
                return AuthResult(
                    success=True,
                    token=token_data.get("access_token", ""),
                    payload=token_data,
                )


class AuthManager:
    """Central authentication manager."""
    
    def __init__(self):
        self._providers: Dict[str, Any] = {}
        self._default_provider = "jwt"
    
    def register_provider(self, name: str, provider) -> None:
        """Register an auth provider."""
        self._providers[name] = provider
    
    def set_default(self, name: str) -> bool:
        """Set default auth provider."""
        if name in self._providers:
            self._default_provider = name
            return True
        return False
    
    async def authenticate(self, credentials: Dict) -> AuthResult:
        """Authenticate using credentials."""
        auth_type = credentials.get("type", self._default_provider)
        provider = self._providers.get(auth_type)
        
        if not provider:
            return AuthResult(success=False, error=f"Unknown auth type: {auth_type}")
        
        return await provider.authenticate(credentials)
    
    async def validate_token(self, token: str, provider_name: str = None) -> AuthResult:
        """Validate a token."""
        provider_name = provider_name or self._default_provider
        provider = self._providers.get(provider_name)
        
        if not provider:
            return AuthResult(success=False, error=f"Provider not found: {provider_name}")
        
        return await provider.validate_token(token)
    
    def get_provider(self, name: str):
        return self._providers.get(name)
    
    def list_providers(self) -> List[str]:
        return list(self._providers.keys())


# Convenience functions
async def create_auth_manager(jwt_secret: str = None) -> AuthManager:
    """Create and configure auth manager."""
    manager = AuthManager()
    
    # Default JWT provider
    jwt_secret = secrets.token_urlsafe(32)
    jwt_auth = JWTAuth(secret_key=jwt_secret)
    manager.register_provider("jwt", jwt_auth)
    
    # API key auth
    api_key_auth = APIKeyAuth()
    manager.register_provider("api_key", api_key_auth)
    
    return manager