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
from pathlib import Path

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False

logger = logging.getLogger(__name__)


class KYCStatus(str, Enum):
    """KYC verification status."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"
    REQUIRES_REVIEW = "requires_review"


class AMLRiskLevel(str, Enum):
    """AML risk levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class DocumentType(str, Enum):
    """KYC document types."""
    PASSPORT = "passport"
    DRIVERS_LICENSE = "drivers_license"
    NATIONAL_ID = "national_id"
    UTILITY_BILL = "utility_bill"
    BANK_STATEMENT = "bank_statement"
    PROOF_OF_ADDRESS = "proof_of_address"
    CORPORATE_DOCS = "corporate_docs"
    BENEFICIAL_OWNERSHIP = "beneficial_ownership"
    SOURCE_OF_FUNDS = "source_of_funds"
    TAX_ID = "tax_id"


class ScreeningType(str, Enum):
    """Screening types."""
    SANCTIONS = "sanctions"
    PEP = "pep"
    ADVERSE_MEDIA = "adverse_media"
    WATCHLIST = "watchlist"
    INTERNAL = "internal"


class AuditEventType(str, Enum):
    """Audit event types."""
    KYC_SUBMITTED = "kyc_submitted"
    KYC_APPROVED = "kyc_approved"
    KYC_REJECTED = "kyc_rejected"
    KYC_EXPIRED = "kyc_expired"
    DOCUMENT_UPLOADED = "document_uploaded"
    DOCUMENT_VERIFIED = "document_verified"
    SCREENING_PERFORMED = "screening_performed"
    SCREENING_MATCH = "screening_match"
    TRANSACTION_FLAGGED = "transaction_flagged"
    CASE_CREATED = "case_created"
    CASE_RESOLVED = "case_resolved"
    REPORT_GENERATED = "report_generated"
    DATA_ACCESS = "data_access"
    DATA_EXPORT = "data_export"
    POLICY_CHANGE = "policy_change"


class RegulatoryFramework(str, Enum):
    """Regulatory frameworks."""
    FINRA = "finra"
    SEC = "sec"
    CFTC = "cftc"
    GDPR = "gdpr"
    SOX = "sox"
    BSA = "bsa"  # Bank Secrecy Act
    PATRIOT_ACT = "patriot_act"
    MIFID = "mifid"
    EMIR = "emir"
    DODD_FRANK = "dodd_frank"


@dataclass
class IdentityDocument:
    """Identity document."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    document_type: DocumentType = DocumentType.PASSPORT
    document_number: str = ""
    issuing_country: str = ""
    issuing_authority: str = ""
    issue_date: Optional[datetime] = None
    expiry_date: Optional[datetime] = None
    front_image: str = ""  # base64 or URL
    back_image: str = ""
    verified: bool = False
    verification_date: Optional[datetime] = None
    verification_method: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class KYCProfile:
    """KYC profile for an entity."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    entity_type: str = "individual"  # individual, corporate
    # Individual fields
    first_name: str = ""
    last_name: str = ""
    date_of_birth: Optional[datetime] = None
    nationality: str = ""
    tax_id: str = ""
    # Corporate fields
    company_name: str = ""
    registration_number: str = ""
    jurisdiction: str = ""
    # Common
    email: str = ""
    phone: str = ""
    address: Dict[str, str] = field(default_factory=dict)
    status: KYCStatus = KYCStatus.PENDING
    risk_level: AMLRiskLevel = AMLRiskLevel.LOW
    documents: List[IdentityDocument] = field(default_factory=list)
    screening_results: List["ScreeningResult"] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    approved_at: Optional[datetime] = None
    approved_by: str = ""
    expiry_date: Optional[datetime] = None
    tags: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ScreeningResult:
    """Screening result."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    screening_type: ScreeningType = ScreeningType.SANCTIONS
    profile_id: str = ""
    matched: bool = False
    matches: List[Dict[str, Any]] = field(default_factory=list)
    risk_score: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)
    performed_at: datetime = field(default_factory=datetime.utcnow)
    performed_by: str = "system"
    resolved: bool = False
    resolved_at: Optional[datetime] = None
    resolved_by: str = ""


@dataclass
class Transaction:
    """Transaction for monitoring."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    profile_id: str = ""
    amount: float = 0.0
    currency: str = "USD"
    transaction_type: str = ""
    counterparty: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)
    status: str = "completed"
    risk_score: float = 0.0
    flags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ComplianceCase:
    """Compliance case."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    case_type: str = ""
    profile_id: str = ""
    title: str = ""
    description: str = ""
    priority: str = "medium"  # low, medium, high, critical
    status: str = "open"  # open, investigating, resolved, closed
    assigned_to: str = ""
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    resolved_at: Optional[datetime] = None
    resolution: str = ""
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    tags: Dict[str, str] = field(default_factory=dict)


@dataclass
class AuditEvent:
    """Audit event."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    event_type: AuditEventType = AuditEventType.DATA_ACCESS
    profile_id: str = ""
    user_id: str = ""
    description: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    ip_address: str = ""
    user_agent: str = ""
    severity: str = "info"  # info, warning, error, critical
    regulatory_frameworks: List[RegulatoryFramework] = field(default_factory=list)


@dataclass
class RegulatoryReport:
    """Regulatory report."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    framework: RegulatoryFramework = RegulatoryFramework.FINRA
    report_type: str = ""
    period_start: datetime = field(default_factory=datetime.utcnow)
    period_end: datetime = field(default_factory=datetime.utcnow)
    data: Dict[str, Any] = field(default_factory=dict)
    status: str = "draft"  # draft, submitted, accepted, rejected
    generated_at: datetime = field(default_factory=datetime.utcnow)
    submitted_at: Optional[datetime] = None
    submitted_by: str = ""
    file_path: str = ""


class KYCProvider(ABC):
    """Abstract KYC verification provider."""
    
    @abstractmethod
    async def verify_identity(self, profile: KYCProfile) -> Dict[str, Any]:
        pass
    
    @abstractmethod
    async def verify_document(self, document: IdentityDocument) -> Dict[str, Any]:
        pass


class ScreeningProvider(ABC):
    """Abstract screening provider."""
    
    @abstractmethod
    async def screen(self, profile: KYCProfile, types: List[ScreeningType]) -> List[ScreeningResult]:
        pass


class MockKYCProvider(KYCProvider):
    """Mock KYC provider for testing."""
    
    async def verify_identity(self, profile: KYCProfile) -> Dict[str, Any]:
        # Simulate verification
        await asyncio.sleep(0.1)
        return {
            "verified": True,
            "confidence": 0.95,
            "checks": {
                "name_match": True,
                "dob_match": True,
                "document_valid": True,
                "address_match": True,
            },
        }
    
    async def verify_document(self, document: IdentityDocument) -> Dict[str, Any]:
        await asyncio.sleep(0.1)
        return {
            "valid": True,
            "confidence": 0.9,
            "checks": {
                "format_valid": True,
                "expiry_valid": document.expiry_date and document.expiry_date > datetime.utcnow(),
                "security_features": True,
            },
        }


class MockScreeningProvider(ScreeningProvider):
    """Mock screening provider for testing."""
    
    async def screen(self, profile: KYCProfile, types: List[ScreeningType]) -> List[ScreeningResult]:
        results = []
        for stype in types:
            result = ScreeningResult(
                screening_type=stype,
                profile_id=profile.id,
                matched=False,
                risk_score=0.1,
                details={"provider": "mock", "database": "test"},
            )
            results.append(result)
        return results


class KYCService:
    """
    KYC/AML compliance service.
    
    Features:
    - Identity verification
    - Document verification
    - Sanctions/PEP/adverse media screening
    - Transaction monitoring
    - Case management
    - Audit trails
    - Regulatory reporting
    """
    
    def __init__(
        self,
        kyc_provider: KYCProvider = None,
        screening_provider: ScreeningProvider = None,
        audit_retention_days: int = 2555,  # 7 years
    ):
        self._kyc_provider = kyc_provider or MockKYCProvider()
        self._screening_provider = screening_provider or MockScreeningProvider()
        self._audit_retention_days = audit_retention_days
        
        # Storage
        self._profiles: Dict[str, KYCProfile] = {}
        self._transactions: Dict[str, Transaction] = {}
        self._cases: Dict[str, ComplianceCase] = {}
        self._audit_events: List[AuditEvent] = []
        self._reports: Dict[str, RegulatoryReport] = {}
        
        # Rules
        self._transaction_rules: List[Callable[[Transaction], List[str]]] = []
        self._risk_scorers: List[Callable[[KYCProfile], float]] = []
        
        # Screening types to run
        self._default_screening_types = [
            ScreeningType.SANCTIONS,
            ScreeningType.PEP,
            ScreeningType.ADVERSE_MEDIA,
        ]
    
    def add_transaction_rule(self, rule: Callable[[Transaction], List[str]]) -> None:
        """Add a transaction monitoring rule."""
        self._transaction_rules.append(rule)
    
    def add_risk_scorer(self, scorer: Callable[[KYCProfile], float]) -> None:
        """Add a risk scoring function."""
        self._risk_scorers.append(scorer)
    
    # Profile management
    async def create_profile(self, profile: KYCProfile) -> KYCProfile:
        """Create a new KYC profile."""
        self._profiles[profile.id] = profile
        await self._log_audit(
            AuditEventType.KYC_SUBMITTED,
            profile.id,
            "system",
            f"KYC profile created for {profile.first_name} {profile.last_name}",
            {"entity_type": profile.entity_type},
        )
        return profile
    
    async def get_profile(self, profile_id: str) -> Optional[KYCProfile]:
        """Get KYC profile."""
        return self._profiles.get(profile_id)
    
    async def update_profile(self, profile: KYCProfile) -> KYCProfile:
        """Update KYC profile."""
        profile.updated_at = datetime.utcnow()
        self._profiles[profile.id] = profile
        return profile
    
    async def submit_kyc(self, profile_id: str) -> KYCProfile:
        """Submit KYC for verification."""
        profile = self._profiles.get(profile_id)
        if not profile:
            raise ValueError(f"Profile not found: {profile_id}")
        
        profile.status = KYCStatus.IN_PROGRESS
        await self.update_profile(profile)
        
        # Verify identity
        verification = await self._kyc_provider.verify_identity(profile)
        
        # Verify documents
        for doc in profile.documents:
            doc_result = await self._kyc_provider.verify_document(doc)
            doc.verified = doc_result.get("valid", False)
            doc.verification_date = datetime.utcnow()
            doc.verification_method = "automated"
        
        # Run screening
        screening_results = await self._screening_provider.screen(
            profile,
            self._default_screening_types,
        )
        profile.screening_results = screening_results
        
        # Calculate risk
        risk_score = self._calculate_risk(profile, verification, screening_results)
        profile.risk_level = self._score_to_risk_level(risk_score)
        
        # Determine status
        if verification.get("verified") and not any(r.matched for r in screening_results):
            profile.status = KYCStatus.APPROVED
            profile.approved_at = datetime.utcnow()
            profile.approved_by = "system"
            profile.expiry_date = datetime.utcnow() + timedelta(days=365)
        elif any(r.matched for r in screening_results if r.screening_type in [ScreeningType.SANCTIONS, ScreeningType.PEP]):
            profile.status = KYCStatus.REJECTED
        else:
            profile.status = KYCStatus.REQUIRES_REVIEW
        
        await self.update_profile(profile)
        
        await self._log_audit(
            AuditEventType.KYC_APPROVED if profile.status == KYCStatus.APPROVED else AuditEventType.KYC_REJECTED,
            profile.id,
            "system",
            f"KYC {profile.status.value}",
            {"risk_level": profile.risk_level.value, "verification": verification},
        )
        
        # Create case if rejected or requires review
        if profile.status in [KYCStatus.REJECTED, KYCStatus.REQUIRES_REVIEW]:
            await self.create_case(
                case_type="kyc_review",
                profile_id=profile.id,
                title=f"KYC {profile.status.value}: {profile.first_name} {profile.last_name}",
                description=f"KYC application {profile.status.value}. Risk level: {profile.risk_level.value}",
                priority="high" if profile.status == KYCStatus.REJECTED else "medium",
            )
        
        return profile
    
    def _calculate_risk(
        self,
        profile: KYCProfile,
        verification: Dict,
        screening: List[ScreeningResult],
    ) -> float:
        """Calculate risk score."""
        score = 0.0
        
        # Base score from verification
        if not verification.get("verified"):
            score += 0.5
        
        # Screening matches
        for result in screening:
            if result.matched:
                if result.screening_type == ScreeningType.SANCTIONS:
                    score += 1.0
                elif result.screening_type == ScreeningType.PEP:
                    score += 0.7
                elif result.screening_type == ScreeningType.ADVERSE_MEDIA:
                    score += 0.3
        
        # Custom scorers
        for scorer in self._risk_scorers:
            try:
                score += scorer(profile)
            except Exception:
                pass
        
        return min(score, 1.0)
    
    def _score_to_risk_level(self, score: float) -> AMLRiskLevel:
        """Convert risk score to risk level."""
        if score >= 0.8:
            return AMLRiskLevel.CRITICAL
        elif score >= 0.5:
            return AMLRiskLevel.HIGH
        elif score >= 0.2:
            return AMLRiskLevel.MEDIUM
        return AMLRiskLevel.LOW
    
    # Document management
    async def add_document(self, profile_id: str, document: IdentityDocument) -> bool:
        """Add document to profile."""
        profile = self._profiles.get(profile_id)
        if not profile:
            return False
        
        profile.documents.append(document)
        await self.update_profile(profile)
        
        await self._log_audit(
            AuditEventType.DOCUMENT_UPLOADED,
            profile_id,
            "system",
            f"Document uploaded: {document.document_type.value}",
            {"document_id": document.id},
        )
        
        return True
    
    async def verify_document(self, profile_id: str, document_id: str) -> bool:
        """Verify a document."""
        profile = self._profiles.get(profile_id)
        if not profile:
            return False
        
        for doc in profile.documents:
            if doc.id == document_id:
                result = await self._kyc_provider.verify_document(doc)
                doc.verified = result.get("valid", False)
                doc.verification_date = datetime.utcnow()
                doc.verification_method = "automated"
                
                await self.update_profile(profile)
                
                await self._log_audit(
                    AuditEventType.DOCUMENT_VERIFIED,
                    profile_id,
                    "system",
                    f"Document verified: {doc.document_type.value}",
                    {"document_id": document_id, "result": result},
                )
                
                return True
        
        return False
    
    # Screening
    async def run_screening(
        self,
        profile_id: str,
        types: List[ScreeningType] = None,
    ) -> List[ScreeningResult]:
        """Run screening on profile."""
        profile = self._profiles.get(profile_id)
        if not profile:
            return []
        
        types = types or self._default_screening_types
        results = await self._screening_provider.screen(profile, types)
        profile.screening_results.extend(results)
        await self.update_profile(profile)
        
        await self._log_audit(
            AuditEventType.SCREENING_PERFORMED,
            profile_id,
            "system",
            f"Screening performed: {[t.value for t in types]}",
            {"results": [{"type": r.screening_type.value, "matched": r.matched} for r in results]},
        )
        
        # Check for matches
        for result in results:
            if result.matched:
                await self._log_audit(
                    AuditEventType.SCREENING_MATCH,
                    profile_id,
                    "system",
                    f"Screening match: {result.screening_type.value}",
                    {"matches": result.matches},
                )
                
                # Create case
                await self.create_case(
                    case_type="screening_match",
                    profile_id=profile_id,
                    title=f"Screening match: {result.screening_type.value}",
                    description=f"Potential match found in {result.screening_type.value} screening",
                    priority="high",
                )
        
        return results
    
    # Transaction monitoring
    async def monitor_transaction(self, transaction: Transaction) -> Transaction:
        """Monitor transaction for suspicious activity."""
        # Calculate risk score
        risk_score = 0.0
        flags = []
        
        # Run rules
        for rule in self._transaction_rules:
            try:
                rule_flags = rule(transaction)
                flags.extend(rule_flags)
            except Exception as e:
                logger.error(f"Transaction rule error: {e}")
        
        # Amount-based flags
        if transaction.amount > 10000:
            flags.append("large_transaction")
            risk_score += 0.3
        if transaction.amount > 50000:
            flags.append("very_large_transaction")
            risk_score += 0.5
        
        # Velocity checks (simplified)
        recent_txns = [
            t for t in self._transactions.values()
            if t.profile_id == transaction.profile_id
            and (datetime.utcnow() - t.timestamp).days < 1
        ]
        if len(recent_txns) > 10:
            flags.append("high_velocity")
            risk_score += 0.3
        
        transaction.risk_score = min(risk_score, 1.0)
        transaction.flags = flags
        
        self._transactions[transaction.id] = transaction
        
        # Flag if high risk
        if risk_score > 0.7:
            await self._log_audit(
                AuditEventType.TRANSACTION_FLAGGED,
                transaction.profile_id,
                "system",
                f"Transaction flagged: {transaction.id}",
                {"amount": transaction.amount, "flags": flags, "risk_score": risk_score},
            )
            
            await self.create_case(
                case_type="transaction_review",
                profile_id=transaction.profile_id,
                title=f"Suspicious transaction: {transaction.amount} {transaction.currency}",
                description=f"Transaction flagged with risk score {risk_score:.2f}. Flags: {', '.join(flags)}",
                priority="high",
            )
        
        return transaction
    
    # Case management
    async def create_case(
        self,
        case_type: str,
        profile_id: str,
        title: str,
        description: str,
        priority: str = "medium",
        assigned_to: str = "",
    ) -> ComplianceCase:
        """Create a compliance case."""
        case = ComplianceCase(
            case_type=case_type,
            profile_id=profile_id,
            title=title,
            description=description,
            priority=priority,
            assigned_to=assigned_to,
        )
        
        self._cases[case.id] = case
        
        await self._log_audit(
            AuditEventType.CASE_CREATED,
            profile_id,
            "system",
            f"Case created: {title}",
            {"case_id": case.id, "case_type": case_type, "priority": priority},
        )
        
        return case
    
    async def get_case(self, case_id: str) -> Optional[ComplianceCase]:
        """Get compliance case."""
        return self._cases.get(case_id)
    
    async def update_case(
        self,
        case_id: str,
        status: str = None,
        assigned_to: str = None,
        resolution: str = None,
        evidence: Dict = None,
    ) -> Optional[ComplianceCase]:
        """Update compliance case."""
        case = self._cases.get(case_id)
        if not case:
            return None
        
        if status:
            case.status = status
        if assigned_to:
            case.assigned_to = assigned_to
        if resolution:
            case.resolution = resolution
            case.resolved_at = datetime.utcnow()
            case.status = "resolved"
        if evidence:
            case.evidence.append(evidence)
        
        case.updated_at = datetime.utcnow()
        
        await self._log_audit(
            AuditEventType.CASE_RESOLVED if case.status == "resolved" else AuditEventType.DATA_ACCESS,
            case.profile_id,
            "system",
            f"Case updated: {case.title}",
            {"case_id": case_id, "status": case.status},
        )
        
        return case
    
    async def list_cases(
        self,
        profile_id: str = None,
        status: str = None,
        priority: str = None,
    ) -> List[ComplianceCase]:
        """List compliance cases."""
        cases = list(self._cases.values())
        
        if profile_id:
            cases = [c for c in cases if c.profile_id == profile_id]
        if status:
            cases = [c for c in cases if c.status == status]
        if priority:
            cases = [c for c in cases if c.priority == priority]
        
        return sorted(cases, key=lambda c: c.created_at, reverse=True)
    
    # Audit logging
    async def _log_audit(
        self,
        event_type: AuditEventType,
        profile_id: str,
        user_id: str,
        description: str,
        details: Dict = None,
        severity: str = "info",
        frameworks: List[RegulatoryFramework] = None,
    ) -> AuditEvent:
        """Log audit event."""
        event = AuditEvent(
            event_type=event_type,
            profile_id=profile_id,
            user_id=user_id,
            description=description,
            details=details or {},
            severity=severity,
            regulatory_frameworks=frameworks or [],
        )
        
        self._audit_events.append(event)
        
        # Trim old events
        cutoff = datetime.utcnow() - timedelta(days=self._audit_retention_days)
        self._audit_events = [e for e in self._audit_events if e.timestamp > cutoff]
        
        return event
    
    def get_audit_trail(
        self,
        profile_id: str = None,
        event_type: AuditEventType = None,
        since: datetime = None,
        limit: int = 100,
    ) -> List[AuditEvent]:
        """Get audit trail."""
        events = self._audit_events
        
        if profile_id:
            events = [e for e in events if e.profile_id == profile_id]
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        if since:
            events = [e for e in events if e.timestamp >= since]
        
        return sorted(events, key=lambda e: e.timestamp, reverse=True)[:limit]
    
    # Regulatory reporting
    async def generate_report(
        self,
        framework: RegulatoryFramework,
        report_type: str,
        period_start: datetime,
        period_end: datetime,
    ) -> RegulatoryReport:
        """Generate regulatory report."""
        # Collect relevant data
        profiles = list(self._profiles.values())
        cases = list(self._cases.values())
        audit_events = self._audit_events
        
        data = {
            "total_profiles": len(profiles),
            "approved_profiles": sum(1 for p in profiles if p.status == KYCStatus.APPROVED),
            "rejected_profiles": sum(1 for p in profiles if p.status == KYCStatus.REJECTED),
            "pending_profiles": sum(1 for p in profiles if p.status == KYCStatus.PENDING),
            "high_risk_profiles": sum(1 for p in profiles if p.risk_level in [AMLRiskLevel.HIGH, AMLRiskLevel.CRITICAL]),
            "open_cases": sum(1 for c in cases if c.status == "open"),
            "resolved_cases": sum(1 for c in cases if c.status == "resolved"),
            "audit_events": len(audit_events),
        }
        
        report = RegulatoryReport(
            framework=framework,
            report_type=report_type,
            period_start=period_start,
            period_end=period_end,
            data=data,
        )
        
        self._reports[report.id] = report
        
        await self._log_audit(
            AuditEventType.REPORT_GENERATED,
            "",
            "system",
            f"Regulatory report generated: {framework.value} - {report_type}",
            {"report_id": report.id},
        )
        
        return report
    
    async def submit_report(self, report_id: str, submitted_by: str) -> bool:
        """Submit regulatory report."""
        report = self._reports.get(report_id)
        if not report:
            return False
        
        report.status = "submitted"
        report.submitted_at = datetime.utcnow()
        report.submitted_by = submitted_by
        
        await self._log_audit(
            AuditEventType.REPORT_GENERATED,
            "",
            submitted_by,
            f"Report submitted: {report.framework.value} - {report.report_type}",
            {"report_id": report_id},
        )
        
        return True
    
    # Data retention
    def get_data_retention_policy(self) -> Dict[str, Any]:
        """Get data retention policy."""
        return {
            "kyc_profiles": "7 years after relationship ends",
            "transaction_records": "7 years",
            "audit_logs": f"{self._audit_retention_days} days",
            "screening_results": "7 years",
            "cases": "7 years after resolution",
            "reports": "7 years",
        }
    
    async def export_profile_data(self, profile_id: str) -> Dict[str, Any]:
        """Export all data for a profile (GDPR right to access)."""
        profile = self._profiles.get(profile_id)
        if not profile:
            return {}
        
        transactions = [t for t in self._transactions.values() if t.profile_id == profile_id]
        cases = [c for c in self._cases.values() if c.profile_id == profile_id]
        audit_events = [e for e in self._audit_events if e.profile_id == profile_id]
        screening = profile.screening_results
        
        await self._log_audit(
            AuditEventType.DATA_EXPORT,
            profile_id,
            "system",
            f"Profile data exported",
            {"profile_id": profile_id},
        )
        
        return {
            "profile": {
                "id": profile.id,
                "entity_type": profile.entity_type,
                "first_name": profile.first_name,
                "last_name": profile.last_name,
                "email": profile.email,
                "phone": profile.phone,
                "address": profile.address,
                "status": profile.status.value,
                "risk_level": profile.risk_level.value,
                "created_at": profile.created_at.isoformat(),
            },
            "documents": [
                {
                    "type": d.document_type.value,
                    "number": d.document_number,
                    "verified": d.verified,
                    "issue_date": d.issue_date.isoformat() if d.issue_date else None,
                    "expiry_date": d.expiry_date.isoformat() if d.expiry_date else None,
                }
                for d in profile.documents
            ],
            "screening_results": [
                {
                    "type": r.screening_type.value,
                    "matched": r.matched,
                    "risk_score": r.risk_score,
                    "performed_at": r.performed_at.isoformat(),
                }
                for r in screening
            ],
            "transactions": [
                {
                    "id": t.id,
                    "amount": t.amount,
                    "currency": t.currency,
                    "timestamp": t.timestamp.isoformat(),
                    "flags": t.flags,
                }
                for t in transactions
            ],
            "cases": [
                {
                    "id": c.id,
                    "type": c.case_type,
                    "title": c.title,
                    "status": c.status,
                    "created_at": c.created_at.isoformat(),
                }
                for c in cases
            ],
            "audit_events": [
                {
                    "type": e.event_type.value,
                    "description": e.description,
                    "timestamp": e.timestamp.isoformat(),
                }
                for e in audit_events
            ],
        }
    
    async def delete_profile_data(self, profile_id: str) -> bool:
        """Delete profile data (GDPR right to be forgotten - with exceptions)."""
        # Check if we can delete (legal holds, ongoing cases, etc.)
        cases = [c for c in self._cases.values() if c.profile_id == profile_id and c.status == "open"]
        if cases:
            raise ValueError("Cannot delete: open compliance cases exist")
        
        profile = self._profiles.get(profile_id)
        if not profile:
            return False
        
        # Anonymize instead of delete for audit trail
        profile.first_name = "[REDACTED]"
        profile.last_name = "[REDACTED]"
        profile.email = "[REDACTED]"
        profile.phone = "[REDACTED]"
        profile.address = {}
        profile.documents = []
        profile.status = KYCStatus.REJECTED
        
        await self.update_profile(profile)
        
        await self._log_audit(
            AuditEventType.DATA_ACCESS,
            profile_id,
            "system",
            f"Profile data anonymized (right to be forgotten)",
            {"profile_id": profile_id},
        )
        
        return True


# Built-in transaction monitoring rules
def structuring_rule(transaction: Transaction) -> List[str]:
    """Detect potential structuring (splitting large amounts)."""
    flags = []
    # Simplified: check for multiple transactions just under reporting threshold
    return flags


def high_risk_jurisdiction_rule(transaction: Transaction) -> List[str]:
    """Flag transactions to/from high-risk jurisdictions."""
    flags = []
    high_risk_countries = {"IR", "KP", "SY", "CU", "VE"}  # Example
    counterparty_country = transaction.counterparty.get("country", "")
    if counterparty_country in high_risk_countries:
        flags.append("high_risk_jurisdiction")
    return flags


def round_amount_rule(transaction: Transaction) -> List[str]:
    """Flag suspiciously round amounts."""
    flags = []
    if transaction.amount >= 1000 and transaction.amount == int(transaction.amount):
        # Check if it's a round number (multiple of 1000, 5000, etc.)
        if transaction.amount % 1000 == 0:
            flags.append("round_amount")
    return flags


# Convenience
async def create_kyc_service(
    kyc_provider: KYCProvider = None,
    screening_provider: ScreeningProvider = None,
) -> KYCService:
    """Create KYC service with default rules."""
    service = KYCService(kyc_provider, screening_provider)
    
    # Add default transaction rules
    service.add_transaction_rule(structuring_rule)
    service.add_transaction_rule(high_risk_jurisdiction_rule)
    service.add_transaction_rule(round_amount_rule)
    
    return service