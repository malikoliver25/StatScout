"""
Great Expectations Adapter for Statscout.
Integrates GX data contracts with existing data quality monitoring.
"""

from __future__ import annotations
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional, Any, Union
from pathlib import Path

try:
    import great_expectations as gx
    from great_expectations.core import ExpectationSuite, ExpectationConfiguration
    from great_expectations.checkpoint import Checkpoint
    from great_expectations.core.batch import BatchRequest
    GX_AVAILABLE = True
except ImportError:
    GX_AVAILABLE = False
    gx = None
    ExpectationSuite = None
    ExpectationConfiguration = None
    Checkpoint = None
    BatchRequest = None

logger = logging.getLogger(__name__)


class GXAdapter:
    """
    Adapter to bridge Statscout's data quality monitoring with Great Expectations.
    """

    def __init__(
        self,
        context_root_dir: str = "/Users/malikoliver/statscout/great_expectations",
    ):
        self.context_root_dir = Path(context_root_dir)
        self._context: Optional[DataContext] = None
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize Great Expectations DataContext."""
        if not GX_AVAILABLE:
            logger.warning("Great Expectations not available (great_expectations not installed)")
            return False
        try:
            self._context = gx.get_context(context_root_dir=str(self.context_root_dir))
            self._initialized = True
            logger.info("Great Expectations context initialized")
            return True
        except Exception as e:
            logger.warning(f"GX initialization failed: {e}")
            return False
            self._context = gx.get_context(context_root_dir=str(self.context_root_dir))
            self._initialized = True
            logger.info("Great Expectations context initialized")
            return True
        except Exception as e:
            logger.warning(f"GX initialization failed: {e}")
            return False

    @property
    def context(self) -> DataContext:
        if not self._initialized:
            self.initialize()
        return self._context

    def is_available(self) -> bool:
        return self._initialized and self._context is not None

    # ============================================================
    # EXPECTATION SUITES
    # ============================================================

    def get_suite(self, suite_name: str):
        """Get or create an expectation suite."""
        if not self.is_available():
            return None

        try:
            return self.context.get_expectation_suite(suite_name)
        except Exception:
            # Create if doesn't exist
            return self.context.create_expectation_suite(suite_name)

    def load_suite_from_file(self, suite_path: str) -> ExpectationSuite:
        """Load expectation suite from JSON file."""
        import json
        with open(suite_path, 'r') as f:
            config = json.load(f)
        return ExpectationSuite(**config)

    # ============================================================
    # CHECKPOINTS
    # ============================================================

    def run_checkpoint(
        self,
        checkpoint_name: str,
        batch_request: BatchRequest = None,
        runtime_batch_request: dict = None,
    ) -> Dict[str, Any]:
        """Run a Great Expectations checkpoint."""
        if not self.is_available():
            raise RuntimeError("GX not initialized")

        try:
            checkpoint = self.context.get_checkpoint(checkpoint_name)
            if runtime_batch_request:
                result = checkpoint.run(runtime_batch_request=runtime_batch_request)
            elif batch_request:
                result = checkpoint.run(batch_request=batch_request)
            else:
                result = checkpoint.run()

            return {
                "success": result.success,
                "run_id": str(result.run_id),
                "run_time": result.run_time,
                "validation_results": [
                    {
                        "success": vr.success,
                        "expectation_suite_name": vr.meta.get("expectation_suite_name"),
                        "statistics": vr.statistics,
                        "results": [
                            {
                                "expectation_type": r.expectation_config.expectation_type,
                                "success": r.success,
                                "kwargs": r.expectation_config.kwargs,
                                "result": r.result,
                            }
                            for r in vr.results
                        ],
                    }
                    for vr in result.list_validation_results()
                ],
            }
        except Exception as e:
            logger.warning(f"Checkpoint {checkpoint_name} failed: {e}")
            return {"success": False, "error": str(e)}

    def validate_batch(
        self,
        datasource_name: str,
        data_asset_name: str,
        suite_name: str,
        batch_parameters: Dict = None,
    ) -> Dict[str, Any]:
        """Validate a batch of data against an expectation suite."""
        if not self.is_available():
            raise RuntimeError("GX not initialized")

        try:
            batch_request = BatchRequest(
                datasource_name=datasource_name,
                data_asset_name=data_asset_name,
                data_connector_name="default_runtime_data_connector_name",
                batch_identifiers={
                    "pipeline_stage": "validation",
                    "batch_id": datetime.utcnow().isoformat(),
                },
            )

            validator = self.context.get_validator(
                batch_request=batch_request,
                expectation_suite_name=suite_name,
            )

            return {
                "success": True,
                "statistics": validator.get_metrics(),
            }
        except Exception as e:
            logger.warning(f"Batch validation failed: {e}")
            return {"success": False, "error": str(e)}

    # ============================================================
    # BATCH VALIDATION FOR PIPELINE INTEGRATION
    # ============================================================

    def validate_odds_batch(
        self,
        db,
        batch_size: int = 1000,
    ) -> Dict[str, Any]:
        """Validate odds snapshots batch."""
        if not self.is_available():
            return {"success": False, "error": "GX not available"}

        # Query odds data
        query = """
            SELECT * FROM odds_snapshots
            ORDER BY ts DESC
            LIMIT ?
        """
        import pandas as pd
        df = pd.read_sql_query(query, db.connection, params=(batch_size,))

        if df.empty:
            return {"success": True, "validated": 0, "message": "No data to validate"}

        # Create runtime batch request
        runtime_batch_request = {
            "datasource_name": "statscout_sqlite",
            "data_connector_name": "default_runtime_data_connector_name",
            "data_asset_name": "odds_snapshots",
            "runtime_parameters": {"batch_data": df},
            "batch_identifiers": {
                "pipeline_stage": "odds_ingestion",
                "batch_id": datetime.utcnow().isoformat(),
            },
        }

        return self.run_checkpoint(
            "odds_snapshots_checkpoint",
            runtime_batch_request=runtime_batch_request,
        )

    def validate_picks_batch(
        self,
        db,
        batch_size: int = 1000,
    ) -> Dict[str, Any]:
        """Validate picks batch."""
        if not self.is_available():
            return {"success": False, "error": "GX not available"}

        query = """
            SELECT * FROM picks
            ORDER BY ts DESC
            LIMIT ?
        """
        import pandas as pd
        df = pd.read_sql_query(query, db.connection, params=(batch_size,))

        if df.empty:
            return {"success": True, "validated": 0, "message": "No data to validate"}

        runtime_batch_request = {
            "datasource_name": "statscout_sqlite",
            "data_connector_name": "default_runtime_data_connector_name",
            "data_asset_name": "picks",
            "runtime_parameters": {"batch_data": df},
            "batch_identifiers": {
                "pipeline_stage": "picks_generation",
                "batch_id": datetime.utcnow().isoformat(),
            },
        }

        return self.run_checkpoint(
            "picks_checkpoint",
            runtime_batch_request=runtime_batch_request,
        )

    def validate_props_batch(
        self,
        db,
        batch_size: int = 1000,
    ) -> Dict[str, Any]:
        """Validate props batch."""
        if not self.is_available():
            return {"success": False, "error": "GX not available"}

        query = """
            SELECT * FROM prop_picks
            ORDER BY ts DESC
            LIMIT ?
        """
        import pandas as pd
        df = pd.read_sql_query(query, db.connection, params=(batch_size,))

        if df.empty:
            return {"success": True, "validated": 0, "message": "No data to validate"}

        runtime_batch_request = {
            "datasource_name": "statscout_sqlite",
            "data_connector_name": "default_runtime_data_connector_name",
            "data_asset_name": "prop_picks",
            "runtime_parameters": {"batch_data": df},
            "batch_identifiers": {
                "pipeline_stage": "props_generation",
                "batch_id": datetime.utcnow().isoformat(),
            },
        }

        return self.run_checkpoint(
            "props_checkpoint",
            runtime_batch_request=runtime_batch_request,
        )

    def validate_weather_batch(
        self,
        db,
        batch_size: int = 1000,
    ) -> Dict[str, Any]:
        """Validate weather batch."""
        if not self.is_available():
            return {"success": False, "error": "GX not available"}

        query = """
            SELECT * FROM weather
            ORDER BY updated_at DESC
            LIMIT ?
        """
        import pandas as pd
        df = pd.read_sql_query(query, db.connection, params=(batch_size,))

        if df.empty:
            return {"success": True, "validated": 0, "message": "No data to validate"}

        runtime_batch_request = {
            "datasource_name": "statscout_sqlite",
            "data_connector_name": "default_runtime_data_connector_name",
            "data_asset_name": "weather",
            "runtime_parameters": {"batch_data": df},
            "batch_identifiers": {
                "pipeline_stage": "weather_ingestion",
                "batch_id": datetime.utcnow().isoformat(),
            },
        }

        return self.run_checkpoint(
            "weather_checkpoint",
            runtime_batch_request=runtime_batch_request,
        )

    def validate_injuries_batch(
        self,
        db,
        batch_size: int = 1000,
    ) -> Dict[str, Any]:
        """Validate injuries batch."""
        if not self.is_available():
            return {"success": False, "error": "GX not available"}

        query = """
            SELECT * FROM injuries
            ORDER BY updated_at DESC
            LIMIT ?
        """
        import pandas as pd
        df = pd.read_sql_query(query, db.connection, params=(batch_size,))

        if df.empty:
            return {"success": True, "validated": 0, "message": "No data to validate"}

        runtime_batch_request = {
            "datasource_name": "statscout_sqlite",
            "data_connector_name": "default_runtime_data_connector_name",
            "data_asset_name": "injuries",
            "runtime_parameters": {"batch_data": df},
            "batch_identifiers": {
                "pipeline_stage": "injuries_ingestion",
                "batch_id": datetime.utcnow().isoformat(),
            },
        }

        return self.run_checkpoint(
            "injuries_checkpoint",
            runtime_batch_request=runtime_batch_request,
        )

    # ============================================================
    # COMPREHENSIVE VALIDATION
    # ============================================================

    def run_all_validations(
        self,
        db,
        batch_size: int = 1000,
    ) -> Dict[str, Any]:
        """Run all data validations and return aggregated results."""
        results = {
            "timestamp": datetime.utcnow().isoformat(),
            "validations": {},
            "overall_success": True,
            "failures": [],
        }

        validations = [
            ("odds", lambda: self.validate_odds_batch(db, batch_size)),
            ("picks", lambda: self.validate_picks_batch(db, batch_size)),
            ("props", lambda: self.validate_props_batch(db, batch_size)),
            ("weather", lambda: self.validate_weather_batch(db, batch_size)),
            ("injuries", lambda: self.validate_injuries_batch(db, batch_size)),
        ]

        for name, validator in validations:
            try:
                result = validator()
                results["validations"][name] = result
                if not result.get("success", False):
                    results["overall_success"] = False
                    results["failures"].append(f"{name}: {result.get('error', 'Validation failed')}")
            except Exception as e:
                results["overall_success"] = False
                results["failures"].append(f"{name}: {str(e)}")
                results["validations"][name] = {"success": False, "error": str(e)}

        return results

    # ============================================================
    # DATA DOCS
    # ============================================================

    def build_data_docs(self) -> bool:
        """Build Great Expectations data docs site."""
        if not self.is_available():
            return False

        try:
            self.context.build_data_docs()
            logger.info("Data docs built successfully")
            return True
        except Exception as e:
            logger.warning(f"Data docs build failed: {e}")
            return False

    def get_data_docs_url(self) -> Optional[str]:
        """Get URL for data docs site."""
        if not self.is_available():
            return None

        try:
            return self.context.get_docs_sites_urls()["local_site"]
        except Exception:
            return None


# ============================================================
# INTEGRATION WITH EXISTING DATA_QUALITY.PY
# ============================================================

class GXDataQualityMonitor:
    """
    Enhanced data quality monitor that uses Great Expectations
    alongside existing monitoring.
    """

    def __init__(
        self,
        db,
        config: Optional[Any] = None,
        gx_adapter: Optional[GXAdapter] = None,
    ):
        self.db = db
        self.config = config
        self.gx = gx_adapter or GXAdapter()
        self._legacy_monitor = None

    def _get_legacy_monitor(self):
        """Lazy-load legacy DataQualityMonitor."""
        if self._legacy_monitor is None:
            from ..monitoring.data_quality import DataQualityMonitor
            self._legacy_monitor = DataQualityMonitor(self.db, self.config)
        return self._legacy_monitor

    async def run_all_checks(self) -> List[Any]:
        """Run both GX and legacy checks."""
        alerts = []

        # Run GX validations
        if self.gx.is_available():
            gx_results = self.gx.run_all_validations(self.db)
            if not gx_results["overall_success"]:
                for failure in gx_results["failures"]:
                    from ..monitoring.data_quality import DataQualityAlert, AlertSeverity
                    alerts.append(DataQualityAlert(
                        alert_type="gx_validation",
                        severity=AlertSeverity.WARNING,
                        message=f"GX validation failed: {failure}",
                        source="great_expectations",
                        details=gx_results["validations"],
                    ))

        # Run legacy checks
        legacy_monitor = self._get_legacy_monitor()
        legacy_alerts = await legacy_monitor.run_all_checks()
        alerts.extend(legacy_alerts)

        return alerts

    def get_gx_report(self) -> Dict[str, Any]:
        """Get GX validation report."""
        if not self.gx.is_available():
            return {"available": False}

        return self.gx.run_all_validations(self.db)


# ============================================================
# FACTORY
# ============================================================

_gx_adapter: Optional[GXAdapter] = None
_gx_monitor: Optional[GXDataQualityMonitor] = None


def get_gx_adapter(
    context_root_dir: str = "/Users/malikoliver/statscout/great_expectations",
) -> GXAdapter:
    """Get or create global GX adapter."""
    global _gx_adapter
    if _gx_adapter is None:
        _gx_adapter = GXAdapter(context_root_dir)
    return _gx_adapter


def get_gx_monitor(
    db,
    config: Optional[Any] = None,
    gx_adapter: Optional[GXAdapter] = None,
) -> GXDataQualityMonitor:
    """Get or create global GX data quality monitor."""
    global _gx_monitor
    if _gx_monitor is None:
        _gx_monitor = GXDataQualityMonitor(db, config, gx_adapter or get_gx_adapter())
    return _gx_monitor


def initialize_gx(
    context_root_dir: str = "/Users/malikoliver/statscout/great_expectations",
) -> bool:
    """Initialize Great Expectations globally."""
    adapter = get_gx_adapter(context_root_dir)
    return adapter.initialize()