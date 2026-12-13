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
from .tenancy import (
    MultiTenancyManager,
    Tenant,
    User,
    Role,
    Subscription,
    Invoice,
    APIKey,
    TenantStorage,
    InMemoryTenantStorage,
    TenantStatus,
    PlanType,
    BillingInterval,
    ResourceType,
    Permission,
    RoleType,
    DEFAULT_PLANS,
    create_multi_tenancy_manager,
)

__all__ = [
    "MultiTenancyManager",
    "Tenant",
    "User",
    "Role",
    "Subscription",
    "Invoice",
    "APIKey",
    "TenantStorage",
    "InMemoryTenantStorage",
    "TenantStatus",
    "PlanType",
    "BillingInterval",
    "ResourceType",
    "Permission",
    "RoleType",
    "DEFAULT_PLANS",
    "create_multi_tenancy_manager",
]

__version__ = "1.0.0"