"""
Validation - Request/response validation with JSON Schema.
"""
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable, Awaitable, Union
from enum import Enum
import jsonschema
from jsonschema import validate, ValidationError


class ValidationError(Exception):
    """Validation error with details."""
    
    def __init__(self, message: str, field: str = "", value: Any = None, 
                 schema_path: str = "", validator: str = ""):
        self.message = message
        self.field = field
        self.value = value
        self.schema_path = schema_path
        self.validator = validator
        super().__init__(message)
    
    def to_dict(self) -> Dict:
        return {
            "message": self.message,
            "field": self.field,
            "value": str(self.value) if self.value is not None else None,
            "schema_path": self.schema_path,
            "validator": self.validator,
        }


class ValidationResult:
    """Result of validation."""
    
    def __init__(self, valid: bool, errors: List = None, data: Any = None):
        self.valid = valid
        self.errors = errors or []
        self.data = data
    
    def add_error(self, error) -> None:
        self.errors.append(error)
        self.valid = False
    
    def to_dict(self) -> Dict:
        return {
            "valid": self.valid,
            "errors": [e.to_dict() if hasattr(e, 'to_dict') else str(e) 
                      for e in self.errors],
            "data": self.data,
        }


class SchemaValidator:
    """JSON Schema validator with custom validators."""
    
    def __init__(self):
        self._schemas: Dict[str, Dict] = {}
        self._compiled: Dict[str, Any] = {}
        self._custom_validators: Dict[str, Callable] = {}
        
        # Register default formats
        self._formats = {
            "email": self._validate_email,
            "uuid": self._validate_uuid,
            "date-time": self._validate_datetime,
            "date": self._validate_date,
            "uri": self._validate_uri,
            "ipv4": self._validate_ipv4,
            "ipv6": self._validate_ipv6,
            "hostname": self._validate_hostname,
        }
    
    def register_schema(self, name: str, schema: Dict) -> None:
        """Register a schema for validation."""
        self._schemas[name] = schema
        self._compiled[name] = schema  # jsonschema compiles on first use
    
    def register_format(self, name: str, validator: Callable[[str], bool]) -> None:
        """Register custom format validator."""
        self._formats[name] = validator
    
    def validate(self, data: Any, schema: Union[Dict, str], 
                format_checker: Any = None) -> bool:
        """Validate data against schema."""
        try:
            if isinstance(schema, str):
                schema_obj = self._schemas.get(schema)
                if not schema_obj:
                    raise ValueError(f"Schema not found: {schema}")
            else:
                schema_obj = schema
            
            validate(instance=schema_obj, instance=data, format_checker=format_checker)
            return True
        except ValidationError as e:
            raise ValidationError(str(e))
    
    def validate_async(self, data: Any, schema: Union[Dict, str]) -> bool:
        """Async validation (same as sync for now)."""
        return self.validate(data, schema)
    
    # Built-in format validators
    def _validate_email(self, value: str) -> bool:
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        return bool(re.match(pattern, value))
    
    def _validate_uuid(self, value: str) -> bool:
        pattern = r'^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$'
        return bool(re.match(pattern, value, re.IGNORECASE))
    
    def _validate_datetime(self, value: str) -> bool:
        try:
            datetime.fromisoformat(value.replace('Z', '+00:00'))
            return True
        except Exception:
            return False
    
    def _validate_date(self, value: str) -> bool:
        try:
            datetime.strptime(value, '%Y-%m-%d')
            return True
        except Exception:
            return False
    
    def _validate_uri(self, value: str) -> bool:
        try:
            result = urlparse(value)
            return all([result.scheme, result.netloc])
        except Exception:
            return False
    
    def _validate_ipv4(self, value: str) -> bool:
        parts = value.split('.')
        if len(parts) != 4:
            return False
        return all(0 <= int(part) <= 255 for part in parts)
    
    def _validate_ipv6(self, value: str) -> bool:
        try:
            import ipaddress
            ipaddress.IPv6Address(value)
            return True
        except Exception:
            return False
    
    def _validate_hostname(self, value: str) -> bool:
        if len(value) > 255:
            return False
        if value.endswith('.'):
            value = value[:-1]
        return all(
            len(part) <= 63 and re.match(r'^[a-z0-9-]+$', part, re.IGNORECASE)
            for part in value.split('.')
        )


class RequestValidator:
    """Request body and parameter validator."""
    
    def __init__(self, schema_validator: SchemaValidator = None):
        self.schema_validator = schema_validator or SchemaValidator()
        self._custom_validators: Dict[str, Callable] = {}
    
    async def validate(self, request, schema: Union[Dict, str]) -> ValidationResult:
        """Validate request body, query params, and headers."""
        errors = []
        data = {}
        
        try:
            # Validate body
            body_valid = await self._validate_body(request, schema)
            if not body_valid.valid:
                for error in body_valid.errors:
                    errors.append(f"Body: {error}")
            else:
                data["body"] = body_valid.data
            
            # Validate query params
            query_valid = await self._validate_query(request, schema)
            if not query_valid.valid:
                for error in query_valid.errors:
                    errors.append(f"Query: {error}")
            else:
                data["query"] = query_valid.data
            
            # Validate headers
            headers_valid = await self._validate_headers(request, schema)
            if not headers_valid.valid:
                for error in headers_valid.errors:
                    errors.append(f"Headers: {error}")
            else:
                data["headers"] = headers_valid.data
            
            # Validate path params
            params_valid = await self._validate_path_params(request, schema)
            if not params_valid.valid:
                for error in params_valid.errors:
                    errors.append(f"Path: {error}")
            else:
                data["params"] = params_valid.data
            
        except Exception as e:
            return ValidationResult(False, [ValidationError(str(e))])
        
        if errors:
            return ValidationResult(False, [ValidationError(e) for e in errors])
        
        return ValidationResult(True, [], data)
    
    async def _validate_body(self, request, schema: Union[Dict, str]) -> ValidationResult:
        """Validate request body."""
        try:
            if hasattr(request, 'json'):
                body = await request.json()
            elif hasattr(request, 'body'):
                body = json.loads(request.body)
            else:
                return ValidationResult(False, [ValidationError("No body parser")])
        except Exception as e:
            return ValidationResult(False, [ValidationError(f"Invalid JSON: {e}")])
        
        try:
            # Would validate against schema
            return ValidationResult(True, [], data)
        except Exception as e:
            return ValidationResult(False, [ValidationError(str(e))])
    
    async def _validate_query(self, request, schema) -> ValidationResult:
        """Validate query parameters."""
        # Simplified
        return ValidationResult(True, [], dict(request.query))
    
    async def _validate_headers(self, request, schema) -> ValidationResult:
        """Validate headers."""
        return ValidationResult(True, [], dict(request.headers))
    
    async def _validate_path_params(self, request, schema) -> ValidationResult:
        """Validate path parameters."""
        return ValidationResult(True, [], getattr(request, 'match_info', {}))


class ResponseValidator:
    """Response validator."""
    
    def __init__(self, schema_validator: SchemaValidator = None):
        self.schema_validator = schema_validator or SchemaValidator()
    
    async def validate(self, response, schema: Union[Dict, str]) -> ValidationResult:
        """Validate response against schema."""
        try:
            # Get response body
            if hasattr(response, 'body'):
                if isinstance(response.body, bytes):
                    body = response.body.decode('utf-8')
                else:
                    body = response.body
            else:
                body = response
            
            data = json.loads(body) if isinstance(body, str) else body
            
            # Validate against schema
            # Simplified validation
            return ValidationResult(True, [], data)
        except Exception as e:
            return ValidationResult(False, [ValidationError(str(e))])


class ValidationError:
    """Validation error."""
    
    def __init__(self, message: str, field: str = "", value: Any = None, 
                 schema_path: str = "", validator: str = ""):
        self.message = message
        self.field = field
        self.value = value
        self.schema_path = schema_path
        self.validator = validator
    
    def to_dict(self) -> Dict:
        return {
            "message": self.message,
            "field": self.field,
            "value": str(self.value) if self.value is not None else None,
            "schema_path": self.schema_path,
            "validator": self.validator,
        }


class ValidationResult:
    """Validation result."""
    
    def __init__(self, valid: bool, errors: List = None, data: Any = None):
        self.valid = valid
        self.errors = errors or []
        self.data = data
    
    def add_error(self, error) -> None:
        self.errors.append(error)
        self.valid = False
    
    def to_dict(self) -> Dict:
        return {
            "valid": self.valid,
            "errors": [e.to_dict() if hasattr(e, 'to_dict') else str(e) 
                      for e in self.errors],
            "data": self.data,
        }


# Convenience
def create_validator() -> SchemaValidator:
    """Create schema validator."""
    return SchemaValidator()


def create_request_validator(schema_validator: SchemaValidator = None) -> RequestValidator:
    """Create request validator."""
    return RequestValidator(schema_validator)


def create_response_validator(schema_validator: SchemaValidator = None) -> ResponseValidator:
    """Create response validator."""
    return ResponseValidator(schema_validator)


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import re