"""
Compliance/KYC - Audit trails, KYC/AML, regulatory compliance.

Features:
- Know Your Customer (KYC) verification
- Anti-Money Laundering (AML) screening
- Audit trail logging
- Regulatory reporting (FINRA, SEC, CFTC, GDPR, SOX)
- Risk scoring and monitoring
- Sanctions screening
- PEP (Politically Exposed Persons) checks
- Transaction monitoring
- Case management
- Data retention and privacy
"""
from .kyc import (
    KYCService,
    KYCProvider,
    ScreeningProvider,
    MockKYCProvider,
    MockScreeningProvider,
    KYCProfile,
    IdentityDocument,
    ScreeningResult,
    Transaction,
    ComplianceCase,
    AuditEvent,
    RegulatoryReport,
    KYCStatus,
    AMLRiskLevel,
    DocumentType,
    ScreeningType,
    AuditEventType,
    RegulatoryFramework,
    create_kyc_service,
    structuring_rule,
    high_risk_jurisdiction_rule,
    round_amount_rule,
)

__all__ = [
    "KYCService",
    "KYCProvider",
    "ScreeningProvider",
    "MockKYCProvider",
    "MockScreeningProvider",
    "KYCProfile",
    "IdentityDocument",
    "ScreeningResult",
    "Transaction",
    "ComplianceCase",
    "AuditEvent",
    "RegulatoryReport",
    "KYCStatus",
    "AMLRiskLevel",
    "DocumentType",
    "ScreeningType",
    "AuditEventType",
    "RegulatoryFramework",
    "create_kyc_service",
    "structuring_rule",
    "high_risk_jurisdiction_rule",
    "round_amount_rule",
]

__version__ = "1.0.0"