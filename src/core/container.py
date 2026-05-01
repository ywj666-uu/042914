"""
依赖注入容器 - 服务注册与生命周期管理
实现单例、工厂模式，支持服务的依赖注入
"""

import threading
from typing import (
    Dict,
    Any,
    Type,
    Optional,
    Callable,
    TypeVar,
    Generic,
    cast,
    overload,
)
from enum import Enum
from contextlib import contextmanager
from functools import lru_cache
import inspect

from src.core.logging import get_logger, LogContext, performance_logger
from src.core.settings import get_settings, AppSettings

T = TypeVar("T")


class Lifecycle(Enum):
    SINGLETON = "singleton"
    TRANSIENT = "transient"
    SCOPED = "scoped"


class ServiceDescriptor:
    def __init__(
        self,
        service_type: Type[Any],
        implementation_type: Optional[Type[Any]] = None,
        factory: Optional[Callable[..., Any]] = None,
        instance: Optional[Any] = None,
        lifecycle: Lifecycle = Lifecycle.SINGLETON,
    ):
        self.service_type = service_type
        self.implementation_type = implementation_type
        self.factory = factory
        self.instance = instance
        self.lifecycle = lifecycle
        self._lock = threading.RLock()


class ScopeContext:
    def __init__(self, container: "DIContainer"):
        self.container = container
        self._scoped_instances: Dict[Type[Any], Any] = {}
        self._is_active = True
    
    def resolve(self, service_type: Type[T]) -> T:
        if not self._is_active:
            raise RuntimeError("Scope context is not active")
        
        if service_type in self._scoped_instances:
            return cast(T, self._scoped_instances[service_type])
        
        descriptor = self.container._get_descriptor(service_type)
        
        if descriptor.lifecycle == Lifecycle.SCOPED:
            instance = self.container._create_instance(descriptor, self)
            self._scoped_instances[service_type] = instance
            return cast(T, instance)
        
        return self.container._resolve_internal(service_type, self)
    
    def __enter__(self) -> "ScopeContext":
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self._is_active = False
        self._scoped_instances.clear()
        return False


class DIContainer:
    def __init__(self, settings: Optional[AppSettings] = None):
        self._services: Dict[Type[Any], ServiceDescriptor] = {}
        self._settings = settings or get_settings()
        self._logger = get_logger("di_container")
        self._lock = threading.RLock()
        self._initialized = False
    
    def register(
        self,
        service_type: Type[T],
        implementation_type: Optional[Type[Any]] = None,
        factory: Optional[Callable[..., Any]] = None,
        instance: Optional[Any] = None,
        lifecycle: Lifecycle = Lifecycle.SINGLETON,
    ) -> "DIContainer":
        with self._lock:
            if service_type in self._services:
                self._logger.warning(f"Overriding service registration for: {service_type.__name__}")
            
            descriptor = ServiceDescriptor(
                service_type=service_type,
                implementation_type=implementation_type or service_type,
                factory=factory,
                instance=instance,
                lifecycle=lifecycle,
            )
            
            self._services[service_type] = descriptor
            self._logger.debug(f"Registered service: {service_type.__name__} with lifecycle: {lifecycle.value}")
            
            return self
    
    def register_singleton(
        self,
        service_type: Type[T],
        implementation_type: Optional[Type[Any]] = None,
        instance: Optional[Any] = None,
    ) -> "DIContainer":
        return self.register(
            service_type,
            implementation_type,
            instance=instance,
            lifecycle=Lifecycle.SINGLETON,
        )
    
    def register_transient(
        self,
        service_type: Type[T],
        implementation_type: Optional[Type[Any]] = None,
        factory: Optional[Callable[..., Any]] = None,
    ) -> "DIContainer":
        return self.register(
            service_type,
            implementation_type,
            factory=factory,
            lifecycle=Lifecycle.TRANSIENT,
        )
    
    def register_scoped(
        self,
        service_type: Type[T],
        implementation_type: Optional[Type[Any]] = None,
        factory: Optional[Callable[..., Any]] = None,
    ) -> "DIContainer":
        return self.register(
            service_type,
            implementation_type,
            factory=factory,
            lifecycle=Lifecycle.SCOPED,
        )
    
    def _get_descriptor(self, service_type: Type[T]) -> ServiceDescriptor:
        if service_type not in self._services:
            raise ValueError(f"Service not registered: {service_type.__name__}")
        return self._services[service_type]
    
    def _resolve_dependencies(
        self,
        implementation_type: Type[Any],
        scope: Optional[ScopeContext] = None,
    ) -> Dict[str, Any]:
        sig = inspect.signature(implementation_type.__init__)
        
        dependencies = {}
        
        for param_name, param in sig.parameters.items():
            if param_name == "self" or param_name == "kwargs":
                continue
            
            if param.annotation == inspect.Parameter.empty:
                if param.default != inspect.Parameter.empty:
                    dependencies[param_name] = param.default
                continue
            
            try:
                if scope:
                    dependencies[param_name] = scope.resolve(param.annotation)
                else:
                    dependencies[param_name] = self._resolve_internal(param.annotation, scope)
            except ValueError:
                if param.default != inspect.Parameter.empty:
                    dependencies[param_name] = param.default
                else:
                    raise
        
        return dependencies
    
    def _create_instance(
        self,
        descriptor: ServiceDescriptor,
        scope: Optional[ScopeContext] = None,
    ) -> Any:
        if descriptor.factory:
            if scope:
                return descriptor.factory(scope)
            return descriptor.factory(self)
        
        if descriptor.implementation_type:
            dependencies = self._resolve_dependencies(descriptor.implementation_type, scope)
            return descriptor.implementation_type(**dependencies)
        
        raise ValueError(f"Cannot create instance for service: {descriptor.service_type.__name__}")
    
    def _resolve_internal(
        self,
        service_type: Type[T],
        scope: Optional[ScopeContext] = None,
    ) -> T:
        descriptor = self._get_descriptor(service_type)
        
        if descriptor.lifecycle == Lifecycle.SINGLETON:
            if descriptor.instance is not None:
                return cast(T, descriptor.instance)
            
            with descriptor._lock:
                if descriptor.instance is not None:
                    return cast(T, descriptor.instance)
                
                instance = self._create_instance(descriptor, scope)
                descriptor.instance = instance
                return cast(T, instance)
        
        elif descriptor.lifecycle == Lifecycle.TRANSIENT:
            return cast(T, self._create_instance(descriptor, scope))
        
        elif descriptor.lifecycle == Lifecycle.SCOPED:
            if scope is None:
                raise ValueError(f"Scoped service {service_type.__name__} requires a scope context")
            return scope.resolve(service_type)
        
        raise ValueError(f"Unknown lifecycle: {descriptor.lifecycle}")
    
    def resolve(self, service_type: Type[T]) -> T:
        with LogContext():
            key = f"resolve:{service_type.__name__}"
            trace_key = performance_logger.start(key)
            
            try:
                instance = self._resolve_internal(service_type)
                performance_logger.end(trace_key, success=True)
                return instance
            except Exception as e:
                performance_logger.end(trace_key, success=False, extra={"error": str(e)})
                raise
    
    def create_scope(self) -> ScopeContext:
        return ScopeContext(self)
    
    @contextmanager
    def scoped(self):
        scope = self.create_scope()
        try:
            yield scope
        finally:
            scope.__exit__(None, None, None)
    
    def is_registered(self, service_type: Type[Any]) -> bool:
        return service_type in self._services
    
    def get_registered_services(self) -> Dict[Type[Any], Lifecycle]:
        return {
            service_type: desc.lifecycle
            for service_type, desc in self._services.items()
        }


_container: Optional[DIContainer] = None
_container_lock = threading.RLock()


def get_container() -> DIContainer:
    global _container
    if _container is None:
        with _container_lock:
            if _container is None:
                _container = DIContainer()
                _initialize_default_services(_container)
    return _container


def _initialize_default_services(container: DIContainer):
    from src.core.settings import AppSettings
    
    container.register_singleton(AppSettings, instance=get_settings())
    
    container._logger.info("Default services initialized")


def register_service(
    service_type: Type[T],
    implementation_type: Optional[Type[Any]] = None,
    lifecycle: Lifecycle = Lifecycle.SINGLETON,
):
    def decorator(cls: Type[Any]) -> Type[Any]:
        container = get_container()
        container.register(
            service_type,
            implementation_type or cls,
            lifecycle=lifecycle,
        )
        return cls
    
    return decorator


def inject(service_type: Type[T]) -> Callable[[Any], T]:
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args, **kwargs):
            container = get_container()
            service = container.resolve(service_type)
            return func(*args, service=service, **kwargs)
        
        return wrapper
    
    return decorator


class ServiceProvider:
    def __init__(self, container: Optional[DIContainer] = None):
        self._container = container or get_container()
    
    def get(self, service_type: Type[T]) -> T:
        return self._container.resolve(service_type)
    
    def __getitem__(self, service_type: Type[T]) -> T:
        return self.get(service_type)


provider = ServiceProvider()
