"""
OpenAPI/Swagger Documentation Generator.
"""
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable, Awaitable, Union
from enum import Enum
import json


class OpenAPIVersion(str, Enum):
    V3_0 = "3.0.0"
    V3_1 = "3.1.0"


@dataclass
class OpenAPIInfo:
    """OpenAPI info object."""
    title: str
    version: str
    description: str = ""
    terms_of_service: str = ""
    contact: Dict = field(default_factory=dict)
    license: Dict = field(default_factory=dict)


@dataclass
class OpenAPIServer:
    """OpenAPI server object."""
    url: str
    description: str = ""
    variables: Dict = field(default_factory=dict)


@dataclass
class OpenAPISecurityScheme:
    """OpenAPI security scheme."""
    type: str  # http, apiKey, oauth2, openIdConnect
    scheme: str = ""  # for http type
    bearer_format: str = ""
    name: str = ""  # for apiKey
    in_: str = ""  # header, query, cookie
    flows: Dict = field(default_factory=dict)
    open_id_connect_url: str = ""


@dataclass
class OpenAPIParameter:
    """OpenAPI parameter object."""
    name: str
    in_: str  # query, header, path, cookie
    description: str = ""
    required: bool = False
    deprecated: bool = False
    allow_empty_value: bool = False
    style: str = "simple"
    explode: bool = False
    allow_reserved: bool = False
    schema: Dict = field(default_factory=dict)
    example: Any = None
    examples: Dict = field(default_factory=dict)


@dataclass
class OpenAPIRequestBody:
    """OpenAPI request body object."""
    description: str = ""
    content: Dict = field(default_factory=dict)
    required: bool = False


@dataclass
class OpenAPIResponse:
    """OpenAPI response object."""
    description: str
    content: Dict = field(default_factory=dict)
    headers: Dict = field(default_factory=dict)
    links: Dict = field(default_factory=dict)


@dataclass
class OpenAPIOperation:
    """OpenAPI operation object."""
    tags: List[str] = field(default_factory=list)
    summary: str = ""
    description: str = ""
    external_docs: Dict = field(default_factory=dict)
    operation_id: str = ""
    parameters: List = field(default_factory=list)
    request_body: Optional[Dict] = None
    responses: Dict = field(default_factory=dict)
    callbacks: Dict = field(default_factory=dict)
    deprecated: bool = False
    security: List = field(default_factory=list)
    servers: List = field(default_factory=list)


@dataclass
class OpenAPIPathItem:
    """OpenAPI path item object."""
    summary: str = ""
    description: str = ""
    get: Optional[Dict] = None
    put: Optional[Dict] = None
    post: Optional[Dict] = None
    delete: Optional[Dict] = None
    options: Optional[Dict] = None
    head: Optional[Dict] = None
    patch: Optional[Dict] = None
    trace: Optional[Dict] = None
    servers: List = field(default_factory=list)
    parameters: List = field(default_factory=list)


class OpenAPIGenerator:
    """
    OpenAPI 3.0 specification generator.
    
    Features:
    - Automatic spec generation from routes
    - Schema generation from Pydantic models
    - Security scheme support
    - Example generation
    - Multiple output formats (JSON, YAML)
    """
    
    def __init__(self, info: 'OpenAPIInfo', version: OpenAPIVersion = OpenAPIVersion.V3_0):
        self.info = info
        self.version = version
        self.servers: List = []
        self.paths: Dict = {}
        self.components = {
            "schemas": {},
            "securitySchemes": {},
            "parameters": {},
            "examples": {},
            "requestBodies": {},
            "headers": {},
            "links": {},
            "callbacks": {},
        }
        self.security: List = []
        self.tags: List = []
        self.external_docs: Dict = {}
    
    def add_server(self, server: 'OpenAPIServer') -> 'OpenAPIGenerator':
        """Add a server."""
        self.servers.append(server)
        return self
    
    def add_tag(self, name: str, description: str = "", 
               external_docs: Dict = None) -> 'OpenAPIGenerator':
        """Add a tag."""
        self.tags.append({
            "name": name,
            "description": description,
            "externalDocs": external_docs,
        })
        return self
    
    def add_security_scheme(self, name: str, scheme: 'OpenAPISecurityScheme') -> 'OpenAPIGenerator':
        """Add a security scheme."""
        self.components["securitySchemes"][name] = scheme
        return self
    
    def add_schema(self, name: str, schema: Dict) -> 'OpenAPIGenerator':
        """Add a schema to components."""
        self.components["schemas"][name] = schema
        return self
    
    def add_parameter(self, name: str, parameter: Dict) -> 'OpenAPIGenerator':
        """Add a reusable parameter."""
        self.components["parameters"][name] = parameter
        return self
    
    def add_path(self, path: str, path_item: Dict) -> 'OpenAPIGenerator':
        """Add a path."""
        self.paths[path] = path_item
        return self
    
    def add_operation(self, path: str, method: str, operation: Dict) -> 'OpenAPIGenerator':
        """Add an operation to a path."""
        if path not in self.paths:
            self.paths[path] = {}
        self.paths[path][method.lower()] = operation
        return self
    
    def add_security(self, security: List[Dict]) -> 'OpenAPIGenerator':
        """Add global security requirements."""
        self.security.extend(security)
        return self
    
    def add_tag(self, tag: Dict) -> 'OpenAPIGenerator':
        """Add a tag."""
        self.tags.append(tag)
        return self
    
    def set_external_docs(self, description: str, url: str) -> 'OpenAPIGenerator':
        """Set external documentation."""
        self.external_docs = {"description": description, "url": url}
        return self
    
    def generate(self) -> Dict:
        """Generate OpenAPI specification."""
        spec = {
            "openapi": self.version.value,
            "info": {
                "title": self.info.title,
                "version": self.info.version,
                "description": self.info.description,
                "termsOfService": self.info.terms_of_service,
                "contact": self.info.contact,
                "license": self.info.license,
            },
            "servers": [
                {"url": s.url, "description": s.description, "variables": s.variables}
                for s in self.servers
            ],
            "paths": self.paths,
            "components": self.components,
            "security": self.security,
            "tags": self.tags,
            "externalDocs": self.external_docs,
        }
        
        # Remove empty fields
        spec = {k: v for k, v in spec.items() if v}
        if "components" in spec:
            spec["components"] = {k: v for k, v in spec["components"].items() if v}
        
        return spec
    
    def to_json(self, indent: int = 2) -> str:
        """Generate JSON string."""
        return json.dumps(self.generate(), indent=2, default=str)
    
    def to_yaml(self) -> str:
        """Generate YAML string."""
        try:
            import yaml
            return yaml.dump(self.generate(), default_flow_style=False, sort_keys=False)
        except ImportError:
            raise ImportError("PyYAML required for YAML output")


class OpenAPISchemaGenerator:
    """Generate OpenAPI schemas from Python types/Pydantic models."""
    
    _type_mapping = {
        str: {"type": "string"},
        int: {"type": "integer"},
        float: {"type": "number"},
        bool: {"type": "boolean"},
        list: {"type": "array"},
        dict: {"type": "object"},
        type(None): {"type": "null"},
    }
    
    @classmethod
    def from_pydantic(cls, model) -> Dict:
        """Generate schema from Pydantic model."""
        if hasattr(model, 'model_json_schema'):
            return model.model_json_schema()
        elif hasattr(model, 'schema'):
            return model.schema()
        return {"type": "object"}
    
    @classmethod
    def from_dataclass(cls, dataclass_type) -> Dict:
        """Generate schema from dataclass."""
        import dataclasses
        if not dataclasses.is_dataclass(dataclass_type):
            return {"type": "object"}
        
        properties = {}
        required = []
        
        for field in dataclasses.fields(dataclass_type):
            field_type = field.type
            field_schema = cls._type_to_schema(field_type)
            field_schema["description"] = field.metadata.get("description", "")
            
            if field.default is not dataclasses.MISSING:
                field_schema["default"] = field.default
            elif field.default_factory is not dataclasses.MISSING:
                field_schema["default"] = field.default_factory()
            else:
                required.append(field.name)
            
            # Handle metadata
            if "description" in field.metadata:
                field_schema["description"] = field.metadata["description"]
            if "example" in field.metadata:
                field_schema["example"] = field.metadata["example"]
            if "format" in field.metadata:
                field_schema["format"] = field.metadata["format"]
            
            properties[field.name] = field_schema
        
        return {
            "type": "object",
            "properties": properties,
            "required": required,
        }
    
    @classmethod
    def _type_to_schema(cls, type_hint) -> Dict:
        """Convert Python type to JSON Schema."""
        from typing import get_origin, get_args, Optional, List, Dict, Union
        import typing
        
        origin = getattr(type_hint, '__origin__', None)
        args = getattr(type_hint, '__args__', ())
        
        if type_hint is str:
            return {"type": "string"}
        elif type_hint is int:
            return {"type": "integer"}
        elif type_hint is float:
            return {"type": "number"}
        elif type_hint is bool:
            return {"type": "boolean"}
        elif type_hint is type(None):
            return {"type": "null"}
        elif origin is list or type_hint is list:
            items = {}
            if args:
                items = cls._type_to_schema(args[0])
            return {"type": "array", "items": items}
        elif origin is dict or type_hint is dict:
            return {"type": "object", "additionalProperties": True}
        elif origin is Union:
            # Handle Optional (Union[X, None])
            non_none_args = [a for a in args if a is not type(None)]
            if len(non_none_args) == 1 and type(None) in args:
                return cls._type_to_schema(non_none_args[0])
            return {"anyOf": [cls._type_to_schema(a) for a in args]}
        elif origin is dict or type_hint is dict:
            return {"type": "object", "additionalProperties": True}
        
        return {"type": "object"}


class OpenAPIDocument:
    """Complete OpenAPI document."""
    
    def __init__(self, info: 'OpenAPIInfo', version: str = "3.0.0"):
        self.info = info
        self.openapi = "3.0.0"
        self.servers = []
        self.paths = {}
        self.components = {
            "schemas": {},
            "securitySchemes": {},
            "parameters": {},
            "examples": {},
            "requestBodies": {},
            "headers": {},
            "links": {},
            "callbacks": {},
        }
        self.security = []
        self.tags = []
        self.externalDocs = {}
    
    def to_dict(self) -> Dict:
        return {
            "openapi": "3.0.0",
            "info": {
                "title": self.info.title,
                "version": self.info.version,
                "description": self.info.description,
                "termsOfService": self.info.terms_of_service,
                "contact": self.info.contact,
                "license": self.info.license,
            },
            "servers": [
                {"url": s.url, "description": s.description, "variables": s.variables}
                for s in self.servers
            ],
            "paths": self.paths,
            "components": {k: v for k, v in self.components.items() if v},
            "security": self.security,
            "tags": self.tags,
            "externalDocs": self.externalDocs,
        }
    
    def to_json(self, indent: int = 2) -> str:
        import json
        return json.dumps(self.to_dict(), indent=2, default=str)
    
    def to_yaml(self) -> str:
        try:
            import yaml
            return yaml.dump(self.to_dict(), default_flow_style=False, sort_keys=False)
        except ImportError:
            raise ImportError("PyYAML required for YAML output")


class OpenAPISpecBuilder:
    """Fluent builder for OpenAPI specification."""
    
    def __init__(self, title: str, version: str, description: str = ""):
        self.spec = OpenAPIDocument(
            OpenAPIInfo(title=title, version=version, description=description)
        )
    
    def server(self, url: str, description: str = "", variables: Dict = None) -> 'OpenAPISpecBuilder':
        self.spec.servers.append({
            "url": url,
            "description": description,
            "variables": variables or {},
        })
        return self
    
    def tag(self, name: str, description: str = "", external_docs: Dict = None) -> 'OpenAPISpecBuilder':
        self.spec.tags.append({
            "name": name,
            "description": description,
            "externalDocs": external_docs,
        })
        return self
    
    def security_scheme(self, name: str, type_: str, **kwargs) -> 'OpenAPISpecBuilder':
        """Add security scheme."""
        scheme = {"type": "http", "scheme": "bearer", "bearerFormat": "JWT"}
        if kwargs.get("type"):
            scheme["type"] = kwargs["type"]
        self.spec.components["securitySchemes"][kwargs.get("name", "bearerAuth")] = scheme
        return self
    
    def schema(self, name: str, schema: Dict) -> 'OpenAPISpecBuilder':
        self.spec.components["schemas"][name] = schema
        return self
    
    def path(self, path: str) -> 'PathBuilder':
        return PathBuilder(self, path)
    
    def security(self, requirements: List[Dict]) -> 'OpenAPISpecBuilder':
        self.spec.security.extend(requirements)
        return self
    
    def build(self) -> Dict:
        return self.spec.to_dict()
    
    def to_json(self, indent: int = 2) -> str:
        import json
        return json.dumps(self.spec.to_dict(), indent=2, default=str)
    
    def to_yaml(self) -> str:
        try:
            import yaml
            return yaml.dump(self.spec.to_dict(), default_flow_style=False, sort_keys=False)
        except ImportError:
            raise ImportError("PyYAML required for YAML output")


class PathBuilder:
    """Fluent path builder."""
    
    def __init__(self, builder: 'OpenAPISpecBuilder', path: str):
        self.builder = builder
        self.path = path
        self.spec.paths[path] = {}
    
    def _add_method(self, method: str, operation: Dict) -> 'PathBuilder':
        self.builder.spec.paths[self.path][method.lower()] = operation
        return self
    
    def get(self, operation: Dict) -> 'PathBuilder':
        return self._add_method("get", operation)
    
    def post(self, operation: Dict) -> 'PathBuilder':
        return self._add_method("post", operation)
    
    def put(self, operation: Dict) -> 'PathBuilder':
        return self._add_method("put", operation)
    
    def delete(self, operation: Dict) -> 'PathBuilder':
        return self._add_method("delete", operation)
    
    def patch(self, operation: Dict) -> 'PathBuilder':
        return self._add_method("patch", operation)
    
    def options(self, operation: Dict) -> 'PathBuilder':
        return self._add_method("options", operation)
    
    def head(self, operation: Dict) -> 'PathBuilder':
        return self._add_method("head", operation)
    
    def trace(self, operation: Dict) -> 'PathBuilder':
        return self._add_method("trace", operation)
    
    def operation(self, operation: Dict) -> 'PathBuilder':
        return self._add_method("operation", operation)
    
    def parameter(self, name: str, in_: str, schema: Dict, 
                 required: bool = False, description: str = "") -> 'PathBuilder':
        """Add path-level parameter."""
        param = {
            "name": name,
            "in": in_,
            "required": required,
            "schema": schema,
            "description": description,
        }
        # Would add to path parameters
        return self
    
    def build(self) -> Dict:
        return self.builder.build()


# Operation builder
class OperationBuilder:
    """Fluent operation builder."""
    
    def __init__(self):
        self.operation = {
            "tags": [],
            "summary": "",
            "description": "",
            "operationId": "",
            "parameters": [],
            "requestBody": None,
            "responses": {},
            "callbacks": {},
            "deprecated": False,
            "security": [],
            "servers": [],
        }
    
    def tags(self, tags: List[str]) -> 'OperationBuilder':
        self.operation["tags"] = tags
        return self
    
    def summary(self, summary: str) -> 'OperationBuilder':
        self.operation["summary"] = summary
        return self
    
    def description(self, description: str) -> 'OperationBuilder':
        self.operation["description"] = description
        return self
    
    def operation_id(self, operation_id: str) -> 'OperationBuilder':
        self.operation["operationId"] = operation_id
        return self
    
    def parameter(self, name: str, in_: str, schema: Dict, 
                 required: bool = False, description: str = "") -> 'OperationBuilder':
        param = {
            "name": name,
            "in": in_,
            "schema": schema,
            "required": required,
            "description": description,
        }
        self.operation["parameters"].append(param)
        return self
    
    def request_body(self, content: Dict, required: bool = True, 
                    description: str = "") -> 'OperationBuilder':
        self.operation["requestBody"] = {
            "description": description,
            "content": content,
            "required": required,
        }
        return self
    
    def response(self, status_code: Union[int, str], description: str,
                content: Dict = None, headers: Dict = None) -> 'OperationBuilder':
        resp = {"description": description}
        if content:
            resp["content"] = content
        if headers:
            resp["headers"] = headers
        self.operation["responses"][str(status_code)] = {
            "description": description,
            "content": content or {},
            "headers": headers or {},
        }
        return self
    
    def security(self, requirements: List[Dict]) -> 'OperationBuilder':
        self.operation["security"] = requirements
        return self
    
    def tag(self, tag: str) -> 'OperationBuilder':
        self.operation["tags"].append(tag)
        return self
    
    def deprecated(self, deprecated: bool = True) -> 'OperationBuilder':
        self.operation["deprecated"] = deprecated
        return self
    
    def build(self) -> Dict:
        return self.operation


# Convenience functions
def create_openapi_spec(title: str, version: str, description: str = "") -> Dict:
    """Create OpenAPI spec from scratch."""
    info = OpenAPIInfo(title=title, version=version, description=description)
    generator = OpenAPIGenerator(info)
    return generator.generate()


def openapi_spec_builder(title: str, version: str, description: str = "") -> 'OpenAPISpecBuilder':
    """Create OpenAPI spec builder."""
    return OpenAPISpecBuilder(title, version, description)


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import TYPE_CHECKING