"""
Router - Request routing with pattern matching.
"""
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable, Awaitable, Pattern
from enum import Enum
import asyncio


class HTTPMethod(str, Enum):
    GET = "GET"
    POST = "POST"
    PUT = "PUT"
    PATCH = "PATCH"
    DELETE = "DELETE"
    OPTIONS = "OPTIONS"
    HEAD = "HEAD"


@dataclass
class Route:
    """API route definition."""
    path: str
    method: str
    handler: callable
    name: str = ""
    summary: str = ""
    description: str = ""
    
    # Auth
    auth_required: bool = True
    roles: List[str] = field(default_factory=list)
    
    # Rate limiting
    rate_limit: Optional[Dict] = None  # {"requests": 100, "window": 60}
    
    # Validation
    request_schema: Optional[Dict] = None
    response_schema: Optional[Dict] = None
    
    # Metadata
    tags: List[str] = field(default_factory=list)
    deprecated: bool = False
    
    # OpenAPI
    operation_id: str = ""
    
    def __post_init__(self):
        if not self.name:
            self.name = f"{self.method}_{self.path.replace('/', '_').replace('{', '').replace('}', '')}"
        if not self.operation_id:
            self.operation_id = self.name


class RouteMatcher:
    """Route pattern matching with parameter extraction."""
    
    def __init__(self):
        self._routes: List[Route] = []
        self._compiled_patterns: Dict[str, Pattern] = {}
    
    def add_route(self, route: Route) -> None:
        """Add a route to the matcher."""
        self._routes.append(route)
        self._compiled_patterns[route.path] = self._compile_pattern(route.path)
    
    def _compile_pattern(self, path: str) -> Pattern:
        """Convert path template to regex pattern."""
        # Convert {param} to named capture groups
        pattern = path
        pattern = re.sub(r'\{([^}]+)\}', r'(?P<\1>[^/]+)', pattern)
        return re.compile(f'^{pattern}$')
    
    def match(self, path: str, method: str) -> Optional[Route]:
        """Match path and method to a route."""
        for route in self._routes:
            if route.method != method and route.method != "ANY":
                continue
            
            pattern = self._compiled_patterns.get(route.path)
            if pattern and pattern.match(path):
                return route
        return None
    
    def extract_params(self, path: str, route: Route) -> Dict[str, str]:
        """Extract path parameters."""
        pattern = self._compiled_patterns.get(route.path)
        if not pattern:
            return {}
        
        match = re.match(route.path.replace('{', '(?P<').replace('}', ')?'), path)
        # Actually use compiled pattern
        pattern = self._compiled_patterns.get(route.path)
        if pattern:
            match = pattern.match(path)
            if match:
                return match.groupdict()
        return {}


class Router:
    """
    Request router with pattern matching.
    
    Features:
    - Path parameter extraction
    - Method-based routing
    - Route prioritization
    - Middleware support
    """
    
    def __init__(self):
        self._matcher = RouteMatcher()
        self._routes: List[Route] = []
        self._middlewares: List[callable] = []
    
    def add_route(self, route: Route) -> None:
        """Add a route."""
        self._matcher.add_route(route)
        self._routes.append(route)
    
    def add_routes(self, routes: List[Route]) -> None:
        """Add multiple routes."""
        for route in routes:
            self.add_route(route)
    
    def get_route(self, path: str, method: str) -> Optional[Route]:
        """Get matching route for path and method."""
        return self._matcher.match(path, method)
    
    def get_routes(self) -> List[Route]:
        """Get all routes."""
        return self._routes.copy()
    
    def get_routes_by_tag(self, tag: str) -> List[Route]:
        """Get routes by tag."""
        return [r for r in self._routes if tag in r.tags]
    
    def add_middleware(self, middleware: callable) -> None:
        """Add global middleware."""
        self._middlewares.append(middleware)
    
    def get_middlewares(self) -> List[callable]:
        return self._middlewares.copy()
    
    def match(self, path: str, method: str) -> Optional[Route]:
        """Match path and method to route."""
        return self._matcher.match(path, method)
    
    def extract_params(self, path: str, route) -> Dict[str, str]:
        """Extract path parameters."""
        return self._matcher.extract_params(path, route)
    
    def get_routes(self) -> List:
        """Get all routes."""
        return self._routes.copy()


# Route builder for fluent API
class RouteBuilder:
    """Fluent route builder."""
    
    def __init__(self, router: Router):
        self._router = router
        self._route = Route(path="", method="GET", handler=lambda r: None)
    
    def path(self, path: str) -> "RouteBuilder":
        self._route.path = path
        return self
    
    def method(self, method: str) -> "RouteBuilder":
        self._route.method = method.upper()
        return self
    
    def handler(self, handler: callable) -> "RouteBuilder":
        self._route.handler = handler
        return self
    
    def name(self, name: str) -> "RouteBuilder":
        self._route.name = name
        return self
    
    def summary(self, summary: str) -> "RouteBuilder":
        self._route.summary = summary
        return self
    
    def description(self, description: str) -> "RouteBuilder":
        self._route.description = description
        return self
    
    def auth_required(self, required: bool = True) -> "RouteBuilder":
        self._route.auth_required = required
        return self
    
    def roles(self, roles: List[str]) -> "RouteBuilder":
        self._route.roles = roles
        return self
    
    def rate_limit(self, requests: int, window: int) -> "RouteBuilder":
        self._route.rate_limit = {"requests": requests, "window": window}
        return self
    
    def request_schema(self, schema: Dict) -> "RouteBuilder":
        self._route.request_schema = schema
        return self
    
    def response_schema(self, schema: Dict) -> "RouteBuilder":
        self._route.response_schema = schema
        return self
    
    def tags(self, tags: List[str]) -> "RouteBuilder":
        self._route.tags = tags
        return self
    
    def deprecated(self, deprecated: bool = True) -> "RouteBuilder":
        self._route.deprecated = deprecated
        return self
    
    def operation_id(self, operation_id: str) -> "RouteBuilder":
        self._route.operation_id = operation_id
        return self
    
    def register(self) -> Route:
        """Register the route."""
        self._router.add_route(self._route)
        return self._route


# Convenience functions
def create_router() -> Router:
    """Create a new router."""
    return Router()


def route(path: str, method: str = "GET") -> RouteBuilder:
    """Create a route builder."""
    return RouteBuilder(Router()).path(path).method(method)


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import re