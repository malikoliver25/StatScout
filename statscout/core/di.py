"""
Dependency Injection Container for StatScout.
Simple, lightweight DI framework with protocol-based interfaces.
"""
from typing import Dict, Type, TypeVar, Protocol, Any, Optional, Callable
from abc import ABC, abstractmethod
import inspect

T = TypeVar('T')


class ServiceContainer:
    """Simple DI container with protocol-based resolution."""
    
    def __init__(self):
        self._services: Dict[Type, Any] = {}
        self._factories: Dict[Type, Callable[[], Any]] = {}
        self._singletons: Dict[Type, Any] = {}
    
    def register(self, interface: Type[T], implementation: Type[T] = None, *, 
                 factory: Callable[[], T] = None, singleton: bool = True) -> None:
        """Register a service implementation or factory."""
        if factory is not None:
            self._factories[interface] = factory
        elif implementation is not None:
            if singleton:
                self._factories[interface] = lambda: implementation()
            else:
                self._factories[interface] = lambda: implementation()
        else:
            raise ValueError("Must provide either implementation or factory")
    
    def register_instance(self, interface: Type[T], instance: T) -> None:
        """Register a pre-created instance (always singleton)."""
        self._singletons[interface] = instance
    
    def get(self, interface: Type[T]) -> T:
        """Get service instance, creating if needed."""
        if interface in self._singletons:
            return self._singletons[interface]
        
        if interface in self._factories:
            instance = self._factories[interface]()
            # Cache as singleton by default
            self._singletons[interface] = instance
            return instance
        
        # Try to auto-resolve if it's a concrete class
        if inspect.isclass(interface) and not hasattr(interface, '_is_protocol'):
            try:
                instance = interface()
                self._singletons[interface] = instance
                return instance
            except Exception:
                pass
        
        raise KeyError(f"No registration found for {interface}")
    
    def has(self, interface: Type[T]) -> bool:
        """Check if service is registered."""
        return interface in self._factories or interface in self._singletons
    
    def clear(self) -> None:
        """Clear all registrations (useful for testing)."""
        self._services.clear()
        self._factories.clear()
        self._singletons.clear()


# Global container instance
_container: Optional[ServiceContainer] = None


def get_container() -> ServiceContainer:
    """Get global container instance."""
    global _container
    if _container is None:
        _container = ServiceContainer()
    return _container


def configure_services(configure_fn: Callable[[ServiceContainer], None]) -> None:
    """Configure the global container."""
    container = get_container()
    configure_fn(container)


def resolve[T](interface: Type[T]) -> T:
    """Resolve a service from the global container."""
    return get_container().get(interface)


def register[T](interface: Type[T], implementation: Type[T] = None, *, 
                factory: Callable[[], T] = None, singleton: bool = True) -> None:
    """Register a service in the global container."""
    get_container().register(interface, implementation, factory=factory, singleton=singleton)


def register_instance[T](interface: Type[T], instance: T) -> None:
    """Register a pre-created instance in the global container."""
    get_container().register_instance(interface, instance)