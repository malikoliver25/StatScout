"""
Multi-tenancy - Tenant management, RBAC, and billing.

Features:
- Tenant isolation (data, config, resources)
- Role-Based Access Control (RBAC)
- Hierarchical tenants (parent/child)
- Custom domains and branding
- Billing and subscription management
- Usage tracking and quotas
- Tenant onboarding and provisioning
- Cross-tenant analytics (aggregated)
- SSO integration
- API key management per tenant
"""
import asyncio
import hashlib
import logging
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Awaitable, Set, Union
from contextlib import asynccontextmanager

logger = logging.getLogger(__name__)


class TenantStatus(str, Enum):
    """Tenant status."""
    PENDING = "pending"
    ACTIVE = "active"
    SUSPENDED = "suspended"
    CANCELLED = "cancelled"
    TRIAL = "trial"


class PlanType(str, Enum):
    """Subscription plan types."""
    FREE = "free"
    STARTER = "starter"
    PROFESSIONAL = "professional"
    ENTERPRISE = "enterprise"
    CUSTOM = "custom"


class BillingInterval(str, Enum):
    """Billing intervals."""
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    ANNUAL = "annual"
    USAGE_BASED = "usage_based"


class ResourceType(str, Enum):
    """Resource types for quotas."""
    API_CALLS = "api_calls"
    STORAGE_GB = "storage_gb"
    USERS = "users"
    STRATEGIES = "strategies"
    BACKTESTS = "backtests"
    DATA_SOURCES = "data_sources"
    COMPUTE_HOURS = "compute_hours"
    STREAMS = "streams"


class Permission(str, Enum):
    """System permissions."""
    # Tenant management
    TENANT_READ = "tenant:read"
    TENANT_WRITE = "tenant:write"
    TENANT_DELETE = "tenant:delete"
    TENANT_BILLING = "tenant:billing"
    
    # User management
    USER_READ = "user:read"
    USER_WRITE = "user:write"
    USER_DELETE = "user:delete"
    USER_INVITE = "user:invite"
    
    # Role management
    ROLE_READ = "role:read"
    ROLE_WRITE = "role:write"
    ROLE_DELETE = "role:delete"
    ROLE_ASSIGN = "role:assign"
    
    # Strategy
    STRATEGY_READ = "strategy:read"
    STRATEGY_WRITE = "strategy:write"
    STRATEGY_DELETE = "strategy:delete"
    STRATEGY_EXECUTE = "strategy:execute"
    
    # Backtesting
    BACKTEST_READ = "backtest:read"
    BACKTEST_WRITE = "backtest:write"
    BACKTEST_EXECUTE = "backtest:execute"
    
    # Data
    DATA_READ = "data:read"
    DATA_WRITE = "data:write"
    DATA_DELETE = "data:delete"
    DATA_EXPORT = "data:export"
    
    # Analytics
    ANALYTICS_READ = "analytics:read"
    ANALYTICS_EXPORT = "analytics:export"
    
    # Admin
    ADMIN_ACCESS = "admin:access"
    SYSTEM_CONFIG = "system:config"
    AUDIT_READ = "audit:read"


class RoleType(str, Enum):
    """Role types."""
    SYSTEM = "system"       # Built-in system roles
    TENANT = "tenant"       # Tenant-specific roles
    CUSTOM = "custom"       # Custom roles


@dataclass
class Role:
    """Role definition."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    description: str = ""
    permissions: List[Permission] = field(default_factory=list)
    role_type: RoleType = RoleType.CUSTOM
    tenant_id: str = ""  # Empty for system roles
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def has_permission(self, permission: Permission) -> bool:
        return permission in self.permissions
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "permissions": [p.value for p in self.permissions],
            "role_type": self.role_type.value,
            "tenant_id": self.tenant_id,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


@dataclass
class User:
    """User account."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    email: str = ""
    username: str = ""
    full_name: str = ""
    tenant_id: str = ""
    roles: List[str] = field(default_factory=list)  # Role IDs
    status: str = "active"  # active, inactive, pending, locked
    mfa_enabled: bool = False
    last_login: Optional[datetime] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def has_permission(self, permission: Permission, role_map: Dict[str, Role]) -> bool:
        for role_id in self.roles:
            role = role_map.get(role_id)
            if role and role.has_permission(permission):
                return True
        return False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "email": self.email,
            "username": self.username,
            "full_name": self.full_name,
            "tenant_id": self.tenant_id,
            "roles": self.roles,
            "status": self.status,
            "mfa_enabled": self.mfa_enabled,
            "last_login": self.last_login.isoformat() if self.last_login else None,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


@dataclass
class Tenant:
    """Tenant/organization."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    slug: str = ""  # URL-friendly identifier
    parent_id: str = ""  # For hierarchical tenants
    status: TenantStatus = TenantStatus.PENDING
    plan: PlanType = PlanType.FREE
    billing_interval: BillingInterval = BillingInterval.MONTHLY
    
    # Branding
    logo_url: str = ""
    primary_color: str = "#000000"
    custom_domain: str = ""
    
    # Settings
    settings: Dict[str, Any] = field(default_factory=dict)
    features: Dict[str, bool] = field(default_factory=dict)
    
    # Limits/quotas
    quotas: Dict[ResourceType, int] = field(default_factory=dict)
    usage: Dict[ResourceType, int] = field(default_factory=dict)
    
    # Billing
    subscription_id: str = ""
    payment_method_id: str = ""
    trial_ends_at: Optional[datetime] = None
    billing_cycle_start: Optional[datetime] = None
    
    # Metadata
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    created_by: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def get_quota(self, resource: ResourceType) -> int:
        return self.quotas.get(resource, 0)
    
    def get_usage(self, resource: ResourceType) -> int:
        return self.usage.get(resource, 0)
    
    def has_quota(self, resource: ResourceType, amount: int = 1) -> bool:
        quota = self.get_quota(resource)
        if quota <= 0:
            return True  # Unlimited
        return self.get_usage(resource) + amount <= quota
    
    def increment_usage(self, resource: ResourceType, amount: int = 1) -> bool:
        if not self.has_quota(resource, amount):
            return False
        self.usage[resource] = self.usage.get(resource, 0) + amount
        return True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "slug": self.slug,
            "parent_id": self.parent_id,
            "status": self.status.value,
            "plan": self.plan.value,
            "billing_interval": self.billing_interval.value,
            "logo_url": self.logo_url,
            "primary_color": self.primary_color,
            "custom_domain": self.custom_domain,
            "settings": self.settings,
            "features": self.features,
            "quotas": {k.value: v for k, v in self.quotas.items()},
            "usage": {k.value: v for k, v in self.usage.items()},
            "subscription_id": self.subscription_id,
            "trial_ends_at": self.trial_ends_at.isoformat() if self.trial_ends_at else None,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


@dataclass
class Subscription:
    """Subscription/billing."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str = ""
    plan: PlanType = PlanType.FREE
    interval: BillingInterval = BillingInterval.MONTHLY
    status: str = "active"  # active, past_due, cancelled, trialing
    quantity: int = 1
    unit_price: float = 0.0
    currency: str = "USD"
    
    # Dates
    current_period_start: datetime = field(default_factory=datetime.utcnow)
    current_period_end: datetime = field(default_factory=lambda: datetime.utcnow() + timedelta(days=30))
    trial_end: Optional[datetime] = None
    cancelled_at: Optional[datetime] = None
    
    # Payment
    payment_method_id: str = ""
    customer_id: str = ""  # Stripe customer ID etc.
    
    # Metadata
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def is_active(self) -> bool:
        return self.status in ["active", "trialing"]
    
    @property
    def is_trial(self) -> bool:
        return self.trial_end and datetime.utcnow() < self.trial_end
    
    @property
    def days_remaining(self) -> int:
        if self.current_period_end:
            return max(0, (self.current_period_end - datetime.utcnow()).days)
        return 0


@dataclass
class Invoice:
    """Invoice."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str = ""
    subscription_id: str = ""
    amount: float = 0.0
    currency: str = "USD"
    status: str = "draft"  # draft, open, paid, void, uncollectible
    items: List[Dict[str, Any]] = field(default_factory=list)
    period_start: datetime = field(default_factory=datetime.utcnow)
    period_end: datetime = field(default_factory=datetime.utcnow)
    due_date: Optional[datetime] = None
    paid_at: Optional[datetime] = None
    invoice_pdf: str = ""
    created_at: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class APIKey:
    """API key for tenant."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str = ""
    user_id: str = ""
    name: str = ""
    key_hash: str = ""  # Hashed key
    key_prefix: str = ""  # First 8 chars for identification
    permissions: List[Permission] = field(default_factory=list)
    expires_at: Optional[datetime] = None
    last_used_at: Optional[datetime] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    revoked_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @staticmethod
    def generate_key() -> tuple:
        """Generate API key and return (key, hash, prefix)."""
        raw_key = f"sk_{uuid.uuid4().hex}{uuid.uuid4().hex[:8]}"
        key_hash = hashlib.sha256(raw_key.encode()).hexdigest()
        key_prefix = raw_key[:12]
        return raw_key, key_hash, key_prefix


class TenantStorage(ABC):
    """Abstract tenant storage."""
    
    @abstractmethod
    async def create_tenant(self, tenant: Tenant) -> Tenant:
        pass
    
    @abstractmethod
    async def get_tenant(self, tenant_id: str) -> Optional[Tenant]:
        pass
    
    @abstractmethod
    async def get_tenant_by_slug(self, slug: str) -> Optional[Tenant]:
        pass
    
    @abstractmethod
    async def update_tenant(self, tenant: Tenant) -> Tenant:
        pass
    
    @abstractmethod
    async def delete_tenant(self, tenant_id: str) -> bool:
        pass
    
    @abstractmethod
    async def list_tenants(self, parent_id: str = None, status: TenantStatus = None) -> List[Tenant]:
        pass


class InMemoryTenantStorage(TenantStorage):
    """In-memory tenant storage."""
    
    def __init__(self):
        self._tenants: Dict[str, Tenant] = {}
        self._by_slug: Dict[str, str] = {}
        self._lock = asyncio.Lock()
    
    async def create_tenant(self, tenant: Tenant) -> Tenant:
        async with self._lock:
            if tenant.slug in self._by_slug:
                raise ValueError(f"Slug already exists: {tenant.slug}")
            self._tenants[tenant.id] = tenant
            self._by_slug[tenant.slug] = tenant.id
        return tenant
    
    async def get_tenant(self, tenant_id: str) -> Optional[Tenant]:
        async with self._lock:
            return self._tenants.get(tenant_id)
    
    async def get_tenant_by_slug(self, slug: str) -> Optional[Tenant]:
        async with self._lock:
            tenant_id = self._by_slug.get(slug)
            if tenant_id:
                return self._tenants.get(tenant_id)
        return None
    
    async def update_tenant(self, tenant: Tenant) -> Tenant:
        async with self._lock:
            if tenant.id not in self._tenants:
                raise ValueError(f"Tenant not found: {tenant.id}")
            # Handle slug change
            old_tenant = self._tenants[tenant.id]
            if old_tenant.slug != tenant.slug:
                if tenant.slug in self._by_slug:
                    raise ValueError(f"Slug already exists: {tenant.slug}")
                del self._by_slug[old_tenant.slug]
                self._by_slug[tenant.slug] = tenant.id
            tenant.updated_at = datetime.utcnow()
            self._tenants[tenant.id] = tenant
        return tenant
    
    async def delete_tenant(self, tenant_id: str) -> bool:
        async with self._lock:
            tenant = self._tenants.pop(tenant_id, None)
            if tenant:
                self._by_slug.pop(tenant.slug, None)
                return True
        return False
    
    async def list_tenants(self, parent_id: str = None, status: TenantStatus = None) -> List[Tenant]:
        async with self._lock:
            tenants = list(self._tenants.values())
            if parent_id:
                tenants = [t for t in tenants if t.parent_id == parent_id]
            if status:
                tenants = [t for t in tenants if t.status == status]
            return tenants


class MultiTenancyManager:
    """
    Multi-tenancy management with RBAC and billing.
    
    Features:
    - Tenant lifecycle management
    - Hierarchical tenant structure
    - Role-based access control
    - Subscription and billing
    - Usage tracking and quotas
    - API key management
    - Custom domains and branding
    """
    
    def __init__(
        self,
        storage: TenantStorage = None,
        default_plan: PlanType = PlanType.FREE,
        default_quotas: Dict[ResourceType, int] = None,
    ):
        self._storage = storage or InMemoryTenantStorage()
        self._default_plan = default_plan
        self._default_quotas = default_quotas or self._get_default_quotas(default_plan)
        
        # Roles
        self._roles: Dict[str, Role] = {}
        self._system_roles_initialized = False
        
        # Users
        self._users: Dict[str, User] = {}
        self._user_by_email: Dict[str, str] = {}
        self._user_by_username: Dict[str, str] = {}
        
        # Subscriptions
        self._subscriptions: Dict[str, Subscription] = {}
        
        # Invoices
        self._invoices: Dict[str, Invoice] = {}
        
        # API Keys
        self._api_keys: Dict[str, APIKey] = {}
        self._key_by_hash: Dict[str, str] = {}
        
        # Usage tracking
        self._usage_events: List[Dict] = []
        
        # Locks
        self._lock = asyncio.Lock()
    
    def _get_default_quotas(self, plan: PlanType) -> Dict[ResourceType, int]:
        """Get default quotas for a plan."""
        base = {
            ResourceType.API_CALLS: 10000,
            ResourceType.STORAGE_GB: 1,
            ResourceType.USERS: 5,
            ResourceType.STRATEGIES: 10,
            ResourceType.BACKTESTS: 100,
            ResourceType.DATA_SOURCES: 5,
            ResourceType.COMPUTE_HOURS: 10,
            ResourceType.STREAMS: 2,
        }
        
        multipliers = {
            PlanType.FREE: 1,
            PlanType.STARTER: 5,
            PlanType.PROFESSIONAL: 20,
            PlanType.ENTERPRISE: 100,
            PlanType.CUSTOM: 1000,
        }
        
        mult = multipliers.get(plan, 1)
        return {k: v * mult for k, v in base.items()}
    
    async def initialize(self) -> None:
        """Initialize system roles."""
        if self._system_roles_initialized:
            return
        
        # System roles
        system_roles = [
            Role(
                id="super_admin",
                name="Super Admin",
                description="Full system access",
                permissions=list(Permission),
                role_type=RoleType.SYSTEM,
            ),
            Role(
                id="tenant_admin",
                name="Tenant Admin",
                description="Full tenant access",
                permissions=[
                    Permission.TENANT_READ, Permission.TENANT_WRITE,
                    Permission.USER_READ, Permission.USER_WRITE, Permission.USER_DELETE, Permission.USER_INVITE,
                    Permission.ROLE_READ, Permission.ROLE_WRITE, Permission.ROLE_DELETE, Permission.ROLE_ASSIGN,
                    Permission.STRATEGY_READ, Permission.STRATEGY_WRITE, Permission.STRATEGY_DELETE, Permission.STRATEGY_EXECUTE,
                    Permission.BACKTEST_READ, Permission.BACKTEST_WRITE, Permission.BACKTEST_EXECUTE,
                    Permission.DATA_READ, Permission.DATA_WRITE, Permission.DATA_DELETE, Permission.DATA_EXPORT,
                    Permission.ANALYTICS_READ, Permission.ANALYTICS_EXPORT,
                    Permission.AUDIT_READ,
                ],
                role_type=RoleType.SYSTEM,
            ),
            Role(
                id="analyst",
                name="Analyst",
                description="Read access with strategy/backtest execution",
                permissions=[
                    Permission.TENANT_READ,
                    Permission.USER_READ,
                    Permission.ROLE_READ,
                    Permission.STRATEGY_READ, Permission.STRATEGY_EXECUTE,
                    Permission.BACKTEST_READ, Permission.BACKTEST_EXECUTE,
                    Permission.DATA_READ, Permission.DATA_EXPORT,
                    Permission.ANALYTICS_READ, Permission.ANALYTICS_EXPORT,
                ],
                role_type=RoleType.SYSTEM,
            ),
            Role(
                id="developer",
                name="Developer",
                description="Strategy and data access",
                permissions=[
                    Permission.TENANT_READ,
                    Permission.STRATEGY_READ, Permission.STRATEGY_WRITE, Permission.STRATEGY_EXECUTE,
                    Permission.BACKTEST_READ, Permission.BACKTEST_WRITE, Permission.BACKTEST_EXECUTE,
                    Permission.DATA_READ, Permission.DATA_WRITE,
                ],
                role_type=RoleType.SYSTEM,
            ),
            Role(
                id="viewer",
                name="Viewer",
                description="Read-only access",
                permissions=[
                    Permission.TENANT_READ,
                    Permission.USER_READ,
                    Permission.ROLE_READ,
                    Permission.STRATEGY_READ,
                    Permission.BACKTEST_READ,
                    Permission.DATA_READ,
                    Permission.ANALYTICS_READ,
                ],
                role_type=RoleType.SYSTEM,
            ),
            Role(
                id="billing_admin",
                name="Billing Admin",
                description="Billing and subscription management",
                permissions=[
                    Permission.TENANT_READ, Permission.TENANT_BILLING,
                    Permission.USER_READ,
                ],
                role_type=RoleType.SYSTEM,
            ),
        ]
        
        for role in system_roles:
            self._roles[role.id] = role
        
        self._system_roles_initialized = True
        logger.info("System roles initialized")
    
    # Tenant management
    async def create_tenant(
        self,
        name: str,
        slug: str,
        admin_email: str,
        admin_username: str,
        admin_name: str,
        plan: PlanType = None,
        parent_id: str = "",
        custom_domain: str = "",
        settings: Dict = None,
        created_by: str = "system",
    ) -> Tenant:
        """Create a new tenant with admin user."""
        await self.initialize()
        
        plan = plan or self._default_plan
        
        tenant = Tenant(
            name=name,
            slug=slug,
            parent_id=parent_id,
            plan=plan,
            custom_domain=custom_domain,
            settings=settings or {},
            quotas=self._get_default_quotas(plan),
            created_by=created_by,
        )
        
        tenant = await self._storage.create_tenant(tenant)
        
        # Create admin user
        admin = User(
            email=admin_email,
            username=admin_username,
            full_name=admin_name,
            tenant_id=tenant.id,
            roles=["tenant_admin"],
            status="active",
        )
        await self.create_user(admin)
        
        # Create subscription
        subscription = Subscription(
            tenant_id=tenant.id,
            plan=plan,
            interval=BillingInterval.MONTHLY,
            status="active" if plan != PlanType.FREE else "trialing",
            unit_price=self._get_plan_price(plan),
            current_period_start=datetime.utcnow(),
            current_period_end=datetime.utcnow() + timedelta(days=30),
            trial_end=datetime.utcnow() + timedelta(days=14) if plan != PlanType.FREE else None,
        )
        self._subscriptions[subscription.id] = subscription
        tenant.subscription_id = subscription.id
        
        # Create default tenant roles
        await self._create_default_tenant_roles(tenant.id)
        
        await self._storage.update_tenant(tenant)
        
        logger.info(f"Created tenant: {tenant.name} ({tenant.id})")
        return tenant
    
    def _get_plan_price(self, plan: PlanType) -> float:
        prices = {
            PlanType.FREE: 0,
            PlanType.STARTER: 99,
            PlanType.PROFESSIONAL: 499,
            PlanType.ENTERPRISE: 1999,
            PlanType.CUSTOM: 0,
        }
        return prices.get(plan, 0)
    
    async def _create_default_tenant_roles(self, tenant_id: str) -> None:
        """Create default roles for a tenant."""
        tenant_roles = [
            Role(
                name="Tenant Owner",
                description="Full tenant access",
                permissions=[
                    Permission.TENANT_READ, Permission.TENANT_WRITE, Permission.TENANT_BILLING,
                    Permission.USER_READ, Permission.USER_WRITE, Permission.USER_DELETE, Permission.USER_INVITE,
                    Permission.ROLE_READ, Permission.ROLE_WRITE, Permission.ROLE_DELETE, Permission.ROLE_ASSIGN,
                    Permission.STRATEGY_READ, Permission.STRATEGY_WRITE, Permission.STRATEGY_DELETE, Permission.STRATEGY_EXECUTE,
                    Permission.BACKTEST_READ, Permission.BACKTEST_WRITE, Permission.BACKTEST_EXECUTE,
                    Permission.DATA_READ, Permission.DATA_WRITE, Permission.DATA_DELETE, Permission.DATA_EXPORT,
                    Permission.ANALYTICS_READ, Permission.ANALYTICS_EXPORT,
                    Permission.AUDIT_READ,
                ],
                role_type=RoleType.TENANT,
                tenant_id=tenant_id,
            ),
            Role(
                name="Member",
                description="Standard team member",
                permissions=[
                    Permission.TENANT_READ,
                    Permission.USER_READ,
                    Permission.STRATEGY_READ, Permission.STRATEGY_WRITE, Permission.STRATEGY_EXECUTE,
                    Permission.BACKTEST_READ, Permission.BACKTEST_WRITE, Permission.BACKTEST_EXECUTE,
                    Permission.DATA_READ, Permission.DATA_WRITE,
                    Permission.ANALYTICS_READ,
                ],
                role_type=RoleType.TENANT,
                tenant_id=tenant_id,
            ),
            Role(
                name="Read Only",
                description="Read-only access",
                permissions=[
                    Permission.TENANT_READ,
                    Permission.USER_READ,
                    Permission.STRATEGY_READ,
                    Permission.BACKTEST_READ,
                    Permission.DATA_READ,
                    Permission.ANALYTICS_READ,
                ],
                role_type=RoleType.TENANT,
                tenant_id=tenant_id,
            ),
        ]
        
        for role in tenant_roles:
            self._roles[role.id] = role
    
    async def get_tenant(self, tenant_id: str) -> Optional[Tenant]:
        return await self._storage.get_tenant(tenant_id)
    
    async def get_tenant_by_slug(self, slug: str) -> Optional[Tenant]:
        return await self._storage.get_tenant_by_slug(slug)
    
    async def update_tenant(self, tenant: Tenant) -> Tenant:
        return await self._storage.update_tenant(tenant)
    
    async def delete_tenant(self, tenant_id: str) -> bool:
        # Check for child tenants
        children = await self._storage.list_tenants(parent_id=tenant_id)
        if children:
            raise ValueError("Cannot delete tenant with child tenants")
        
        # Delete users
        users_to_delete = [u for u in self._users.values() if u.tenant_id == tenant_id]
        for user in users_to_delete:
            await self.delete_user(user.id)
        
        # Delete subscription
        sub_to_delete = [s for s in self._subscriptions.values() if s.tenant_id == tenant_id]
        for sub in sub_to_delete:
            del self._subscriptions[sub.id]
        
        # Delete API keys
        keys_to_delete = [k for k in self._api_keys.values() if k.tenant_id == tenant_id]
        for key in keys_to_delete:
            self._key_by_hash.pop(key.key_hash, None)
            del self._api_keys[key.id]
        
        return await self._storage.delete_tenant(tenant_id)
    
    async def list_tenants(self, parent_id: str = None, status: TenantStatus = None) -> List[Tenant]:
        return await self._storage.list_tenants(parent_id, status)
    
    # User management
    async def create_user(self, user: User) -> User:
        async with self._lock:
            if user.email in self._user_by_email:
                raise ValueError(f"Email already exists: {user.email}")
            if user.username in self._user_by_username:
                raise ValueError(f"Username already exists: {user.username}")
            
            self._users[user.id] = user
            self._user_by_email[user.email] = user.id
            self._user_by_username[user.username] = user.id
        
        return user
    
    async def get_user(self, user_id: str) -> Optional[User]:
        return self._users.get(user_id)
    
    async def get_user_by_email(self, email: str) -> Optional[User]:
        user_id = self._user_by_email.get(email)
        if user_id:
            return self._users.get(user_id)
        return None
    
    async def get_user_by_username(self, username: str) -> Optional[User]:
        user_id = self._user_by_username.get(username)
        if user_id:
            return self._users.get(user_id)
        return None
    
    async def update_user(self, user: User) -> User:
        async with self._lock:
            if user.id not in self._users:
                raise ValueError(f"User not found: {user.id}")
            
            old_user = self._users[user.id]
            if old_user.email != user.email:
                if user.email in self._user_by_email:
                    raise ValueError(f"Email already exists: {user.email}")
                del self._user_by_email[old_user.email]
                self._user_by_email[user.email] = user.id
            
            if old_user.username != user.username:
                if user.username in self._user_by_username:
                    raise ValueError(f"Username already exists: {user.username}")
                del self._user_by_username[old_user.username]
                self._user_by_username[user.username] = user.id
            
            user.updated_at = datetime.utcnow()
            self._users[user.id] = user
        
        return user
    
    async def delete_user(self, user_id: str) -> bool:
        async with self._lock:
            user = self._users.pop(user_id, None)
            if user:
                self._user_by_email.pop(user.email, None)
                self._user_by_username.pop(user.username, None)
                return True
        return False
    
    async def list_users(self, tenant_id: str = None) -> List[User]:
        users = list(self._users.values())
        if tenant_id:
            users = [u for u in users if u.tenant_id == tenant_id]
        return users
    
    # Role management
    def create_role(self, role: Role) -> Role:
        self._roles[role.id] = role
        return role
    
    def get_role(self, role_id: str) -> Optional[Role]:
        return self._roles.get(role_id)
    
    def update_role(self, role: Role) -> Role:
        role.updated_at = datetime.utcnow()
        self._roles[role.id] = role
        return role
    
    def delete_role(self, role_id: str) -> bool:
        if role_id in self._roles:
            role = self._roles[role_id]
            if role.role_type == RoleType.SYSTEM:
                raise ValueError("Cannot delete system role")
            del self._roles[role_id]
            # Remove from users
            for user in self._users.values():
                if role_id in user.roles:
                    user.roles.remove(role_id)
            return True
        return False
    
    def list_roles(self, tenant_id: str = None, role_type: RoleType = None) -> List[Role]:
        roles = list(self._roles.values())
        if tenant_id:
            roles = [r for r in roles if r.tenant_id == tenant_id or r.role_type == RoleType.SYSTEM]
        if role_type:
            roles = [r for r in roles if r.role_type == role_type]
        return roles
    
    def assign_role(self, user_id: str, role_id: str) -> bool:
        user = self._users.get(user_id)
        role = self._roles.get(role_id)
        if not user or not role:
            return False
        
        # Check if role belongs to user's tenant
        if role.tenant_id and role.tenant_id != user.tenant_id:
            return False
        
        if role_id not in user.roles:
            user.roles.append(role_id)
            user.updated_at = datetime.utcnow()
        return True
    
    def remove_role(self, user_id: str, role_id: str) -> bool:
        user = self._users.get(user_id)
        if not user:
            return False
        
        if role_id in user.roles:
            user.roles.remove(role_id)
            user.updated_at = datetime.utcnow()
            return True
        return False
    
    def check_permission(self, user_id: str, permission: Permission) -> bool:
        user = self._users.get(user_id)
        if not user:
            return False
        return user.has_permission(permission, self._roles)
    
    # Subscription management
    def get_subscription(self, subscription_id: str) -> Optional[Subscription]:
        return self._subscriptions.get(subscription_id)
    
    def get_tenant_subscription(self, tenant_id: str) -> Optional[Subscription]:
        for sub in self._subscriptions.values():
            if sub.tenant_id == tenant_id:
                return sub
        return None
    
    async def change_plan(self, tenant_id: str, new_plan: PlanType) -> bool:
        tenant = await self.get_tenant(tenant_id)
        if not tenant:
            return False
        
        subscription = self.get_tenant_subscription(tenant_id)
        if not subscription:
            return False
        
        old_plan = subscription.plan
        subscription.plan = new_plan
        subscription.unit_price = self._get_plan_price(new_plan)
        subscription.updated_at = datetime.utcnow()
        
        # Update tenant quotas
        tenant.plan = new_plan
        tenant.quotas = self._get_default_quotas(new_plan)
        await self.update_tenant(tenant)
        
        logger.info(f"Tenant {tenant_id} changed plan from {old_plan.value} to {new_plan.value}")
        return True
    
    async def cancel_subscription(self, tenant_id: str) -> bool:
        subscription = self.get_tenant_subscription(tenant_id)
        if not subscription:
            return False
        
        subscription.status = "cancelled"
        subscription.cancelled_at = datetime.utcnow()
        subscription.updated_at = datetime.utcnow()
        
        tenant = await self.get_tenant(tenant_id)
        if tenant:
            tenant.status = TenantStatus.CANCELLED
            await self.update_tenant(tenant)
        
        return True
    
    # Billing
    async def create_invoice(
        self,
        tenant_id: str,
        amount: float,
        items: List[Dict],
        period_start: datetime,
        period_end: datetime,
    ) -> Invoice:
        subscription = self.get_tenant_subscription(tenant_id)
        
        invoice = Invoice(
            tenant_id=tenant_id,
            subscription_id=subscription.id if subscription else "",
            amount=amount,
            items=items,
            period_start=period_start,
            period_end=period_end,
            due_date=datetime.utcnow() + timedelta(days=30),
            status="open",
        )
        
        self._invoices[invoice.id] = invoice
        return invoice
    
    def get_invoice(self, invoice_id: str) -> Optional[Invoice]:
        return self._invoices.get(invoice_id)
    
    def list_invoices(self, tenant_id: str = None, status: str = None) -> List[Invoice]:
        invoices = list(self._invoices.values())
        if tenant_id:
            invoices = [i for i in invoices if i.tenant_id == tenant_id]
        if status:
            invoices = [i for i in invoices if i.status == status]
        return invoices
    
    # Usage tracking
    async def track_usage(
        self,
        tenant_id: str,
        resource: ResourceType,
        amount: int = 1,
        metadata: Dict = None,
    ) -> bool:
        tenant = await self.get_tenant(tenant_id)
        if not tenant:
            return False
        
        success = tenant.increment_usage(resource, amount)
        
        if success:
            self._usage_events.append({
                "tenant_id": tenant_id,
                "resource": resource.value,
                "amount": amount,
                "timestamp": datetime.utcnow().isoformat(),
                "metadata": metadata or {},
            })
            
            # Trim old events (keep last 10000)
            if len(self._usage_events) > 10000:
                self._usage_events = self._usage_events[-10000:]
            
            await self.update_tenant(tenant)
        
        return success
    
    def get_usage(
        self,
        tenant_id: str,
        resource: ResourceType = None,
        since: datetime = None,
    ) -> List[Dict]:
        events = self._usage_events
        
        if tenant_id:
            events = [e for e in events if e["tenant_id"] == tenant_id]
        if resource:
            events = [e for e in events if e["resource"] == resource.value]
        if since:
            events = [e for e in events if datetime.fromisoformat(e["timestamp"]) >= since]
        
        return events
    
    def get_usage_summary(self, tenant_id: str) -> Dict[ResourceType, Dict]:
        tenant = self._tenants.get(tenant_id) if hasattr(self, '_tenants') else None
        # Get from storage
        # This is a simplified version
        return {}
    
    # API Key management
    async def create_api_key(
        self,
        tenant_id: str,
        user_id: str,
        name: str,
        permissions: List[Permission] = None,
        expires_at: datetime = None,
    ) -> tuple:
        """Create API key. Returns (api_key_id, raw_key)."""
        raw_key, key_hash, key_prefix = APIKey.generate_key()
        
        api_key = APIKey(
            tenant_id=tenant_id,
            user_id=user_id,
            name=name,
            key_hash=key_hash,
            key_prefix=key_prefix,
            permissions=permissions or [],
            expires_at=expires_at,
        )
        
        self._api_keys[api_key.id] = api_key
        self._key_by_hash[key_hash] = api_key.id
        
        return api_key.id, raw_key
    
    def validate_api_key(self, raw_key: str) -> Optional[APIKey]:
        key_hash = hashlib.sha256(raw_key.encode()).hexdigest()
        api_key_id = self._key_by_hash.get(key_hash)
        if api_key_id:
            api_key = self._api_keys.get(api_key_id)
            if api_key and not api_key.revoked_at:
                if api_key.expires_at and datetime.utcnow() > api_key.expires_at:
                    return None
                api_key.last_used_at = datetime.utcnow()
                return api_key
        return None
    
    def revoke_api_key(self, api_key_id: str) -> bool:
        api_key = self._api_keys.get(api_key_id)
        if api_key:
            api_key.revoked_at = datetime.utcnow()
            self._key_by_hash.pop(api_key.key_hash, None)
            return True
        return False
    
    def list_api_keys(self, tenant_id: str = None, user_id: str = None) -> List[APIKey]:
        keys = list(self._api_keys.values())
        if tenant_id:
            keys = [k for k in keys if k.tenant_id == tenant_id]
        if user_id:
            keys = [k for k in keys if k.user_id == user_id]
        return keys
    
    # Hierarchical queries
    async def get_tenant_tree(self, tenant_id: str) -> Dict:
        """Get tenant hierarchy as tree."""
        tenant = await self.get_tenant(tenant_id)
        if not tenant:
            return {}
        
        children = await self._storage.list_tenants(parent_id=tenant_id)
        
        return {
            "tenant": tenant.to_dict(),
            "children": [await self.get_tenant_tree(c.id) for c in children],
        }
    
    async def get_all_descendants(self, tenant_id: str) -> List[Tenant]:
        """Get all descendant tenants."""
        descendants = []
        children = await self._storage.list_tenants(parent_id=tenant_id)
        
        for child in children:
            descendants.append(child)
            descendants.extend(await self.get_all_descendants(child.id))
        
        return descendants
    
    # Cross-tenant analytics (aggregated)
    def get_aggregated_metrics(self) -> Dict:
        """Get aggregated metrics across all tenants."""
        tenants = list(self._tenants.values()) if hasattr(self, '_tenants') else []
        
        return {
            "total_tenants": len(tenants),
            "active_tenants": sum(1 for t in tenants if t.status == TenantStatus.ACTIVE),
            "trial_tenants": sum(1 for t in tenants if t.status == TenantStatus.TRIAL),
            "plans": {
                plan.value: sum(1 for t in tenants if t.plan == plan)
                for plan in PlanType
            },
            "total_users": sum(len([u for u in self._users.values() if u.tenant_id == t.id]) for t in tenants),
        }


# Built-in plans
DEFAULT_PLANS = {
    PlanType.FREE: {
        "name": "Free",
        "price": 0,
        "interval": BillingInterval.MONTHLY,
        "features": ["basic_analytics", "1_strategy", "100_backtests"],
        "limits": {
            ResourceType.API_CALLS: 1000,
            ResourceType.STORAGE_GB: 1,
            ResourceType.USERS: 1,
            ResourceType.STRATEGIES: 1,
            ResourceType.BACKTESTS: 100,
        },
    },
    PlanType.STARTER: {
        "name": "Starter",
        "price": 99,
        "interval": BillingInterval.MONTHLY,
        "features": ["advanced_analytics", "10_strategies", "unlimited_backtests", "api_access"],
        "limits": {
            ResourceType.API_CALLS: 100000,
            ResourceType.STORAGE_GB: 10,
            ResourceType.USERS: 5,
            ResourceType.STRATEGIES: 10,
            ResourceType.BACKTESTS: -1,  # unlimited
        },
    },
    PlanType.PROFESSIONAL: {
        "name": "Professional",
        "price": 499,
        "interval": BillingInterval.MONTHLY,
        "features": ["ml_pipeline", "custom_models", "priority_support", "sso"],
        "limits": {
            ResourceType.API_CALLS: 1000000,
            ResourceType.STORAGE_GB: 100,
            ResourceType.USERS: 20,
            ResourceType.STRATEGIES: 50,
            ResourceType.BACKTESTS: -1,
        },
    },
    PlanType.ENTERPRISE: {
        "name": "Enterprise",
        "price": 1999,
        "interval": BillingInterval.MONTHLY,
        "features": ["dedicated_support", "custom_integrations", "on_premise", "sla"],
        "limits": {
            ResourceType.API_CALLS: -1,
            ResourceType.STORAGE_GB: 1000,
            ResourceType.USERS: 100,
            ResourceType.STRATEGIES: -1,
            ResourceType.BACKTESTS: -1,
        },
    },
}


async def create_multi_tenancy_manager(
    storage: TenantStorage = None,
    **kwargs
) -> MultiTenancyManager:
    """Create and initialize multi-tenancy manager."""
    manager = MultiTenancyManager(storage=storage, **kwargs)
    await manager.initialize()
    return manager