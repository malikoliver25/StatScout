"""
Great Expectations Checkpoints with Slack/Email Actions.
"""

from __future__ import annotations
import os
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional, Any

try:
    from great_expectations.checkpoint import Checkpoint
    from great_expectations.core.batch import BatchRequest
    from great_expectations.core.expectation_suite import ExpectationSuite
    GX_AVAILABLE = True
except ImportError:
    GX_AVAILABLE = False
    Checkpoint = None
    BatchRequest = None
    ExpectationSuite = None

logger = logging.getLogger(__name__)


def create_odds_checkpoint(context, slack_webhook: str = None) -> Checkpoint:
    """Create checkpoint for odds snapshots validation."""
    actions = [
        {"name": "store_validation_result", "action": {"class_name": "StoreValidationResultAction"}},
        {"name": "store_evaluation_params", "action": {"class_name": "StoreEvaluationParametersAction"}},
        {"name": "update_data_docs", "action": {"class_name": "UpdateDataDocsAction"}},
    ]

    if slack_webhook:
        actions.append({
            "name": "slack_notification",
            "action": {
                "class_name": "SlackNotificationAction",
                "slack_webhook": slack_webhook,
                "notify_on": "failure",
                "renderer": {
                    "module_name": "great_expectations.render.renderer.slack_renderer",
                    "class_name": "SlackRenderer",
                },
            },
        })

    return Checkpoint(
        name="odds_snapshots_checkpoint",
        run_name_template="odds-validation-%Y%m%d-%H%M%S",
        data_context=context,
        batch_request=BatchRequest(
            datasource_name="statscout_sqlite",
            data_connector_name="odds_snapshots_connector",
            data_asset_name="odds_snapshots",
        ),
        expectation_suite_name="odds_snapshots_suite",
        action_list=actions,
    )


def create_picks_checkpoint(context, slack_webhook: str = None) -> Checkpoint:
    """Create checkpoint for picks validation."""
    actions = [
        {"name": "store_validation_result", "action": {"class_name": "StoreValidationResultAction"}},
        {"name": "store_evaluation_params", "action": {"class_name": "StoreEvaluationParametersAction"}},
        {"name": "update_data_docs", "action": {"class_name": "UpdateDataDocsAction"}},
    ]

    if slack_webhook:
        actions.append({
            "name": "slack_notification",
            "action": {
                "class_name": "SlackNotificationAction",
                "slack_webhook": slack_webhook,
                "notify_on": "failure",
                "renderer": {
                    "module_name": "great_expectations.render.renderer.slack_renderer",
                    "class_name": "SlackRenderer",
                },
            },
        })

    return Checkpoint(
        name="picks_checkpoint",
        run_name_template="picks-validation-%Y%m%d-%H%M%S",
        data_context=context,
        batch_request=BatchRequest(
            datasource_name="statscout_sqlite",
            data_connector_name="picks_connector",
            data_asset_name="picks",
        ),
        expectation_suite_name="picks_suite",
        action_list=actions,
    )


def create_props_checkpoint(context, slack_webhook: str = None) -> Checkpoint:
    """Create checkpoint for props validation."""
    actions = [
        {"name": "store_validation_result", "action": {"class_name": "StoreValidationResultAction"}},
        {"name": "store_evaluation_params", "action": {"class_name": "StoreEvaluationParametersAction"}},
        {"name": "update_data_docs", "action": {"class_name": "UpdateDataDocsAction"}},
    ]

    if slack_webhook:
        actions.append({
            "name": "slack_notification",
            "action": {
                "class_name": "SlackNotificationAction",
                "slack_webhook": slack_webhook,
                "notify_on": "failure",
                "renderer": {
                    "module_name": "great_expectations.render.renderer.slack_renderer",
                    "class_name": "SlackRenderer",
                },
            },
        })

    return Checkpoint(
        name="props_checkpoint",
        run_name_template="props-validation-%Y%m%d-%H%M%S",
        data_context=context,
        batch_request=BatchRequest(
            datasource_name="statscout_sqlite",
            data_connector_name="props_connector",
            data_asset_name="prop_picks",
        ),
        expectation_suite_name="props_suite",
        action_list=actions,
    )


def create_weather_checkpoint(context, slack_webhook: str = None) -> Checkpoint:
    """Create checkpoint for weather validation."""
    actions = [
        {"name": "store_validation_result", "action": {"class_name": "StoreValidationResultAction"}},
        {"name": "store_evaluation_params", "action": {"class_name": "StoreEvaluationParametersAction"}},
        {"name": "update_data_docs", "action": {"class_name": "UpdateDataDocsAction"}},
    ]

    if slack_webhook:
        actions.append({
            "name": "slack_notification",
            "action": {
                "class_name": "SlackNotificationAction",
                "slack_webhook": slack_webhook,
                "notify_on": "failure",
                "renderer": {
                    "module_name": "great_expectations.render.renderer.slack_renderer",
                    "class_name": "SlackRenderer",
                },
            },
        })

    return Checkpoint(
        name="weather_checkpoint",
        run_name_template="weather-validation-%Y%m%d-%H%M%S",
        data_context=context,
        batch_request=BatchRequest(
            datasource_name="statscout_sqlite",
            data_connector_name="weather_connector",
            data_asset_name="weather",
        ),
        expectation_suite_name="weather_suite",
        action_list=actions,
    )


def create_injuries_checkpoint(context, slack_webhook: str = None) -> Checkpoint:
    """Create checkpoint for injuries validation."""
    actions = [
        {"name": "store_validation_result", "action": {"class_name": "StoreValidationResultAction"}},
        {"name": "store_evaluation_params", "action": {"class_name": "StoreEvaluationParametersAction"}},
        {"name": "update_data_docs", "action": {"class_name": "UpdateDataDocsAction"}},
    ]

    if slack_webhook:
        actions.append({
            "name": "slack_notification",
            "action": {
                "class_name": "SlackNotificationAction",
                "slack_webhook": slack_webhook,
                "notify_on": "failure",
                "renderer": {
                    "module_name": "great_expectations.render.renderer.slack_renderer",
                    "class_name": "SlackRenderer",
                },
            },
        })

    return Checkpoint(
        name="injuries_checkpoint",
        run_name_template="injuries-validation-%Y%m%d-%H%M%S",
        data_context=context,
        batch_request=BatchRequest(
            datasource_name="statscout_sqlite",
            data_connector_name="injuries_connector",
            data_asset_name="injuries",
        ),
        expectation_suite_name="injuries_suite",
        action_list=actions,
    )


def create_master_checkpoint(context, slack_webhook: str = None) -> Checkpoint:
    """Create master checkpoint that runs all validations."""
    actions = [
        {"name": "store_validation_result", "action": {"class_name": "StoreValidationResultAction"}},
        {"name": "store_evaluation_params", "action": {"class_name": "StoreEvaluationParametersAction"}},
        {"name": "update_data_docs", "action": {"class_name": "UpdateDataDocsAction"}},
    ]

    if slack_webhook:
        actions.append({
            "name": "slack_notification",
            "action": {
                "class_name": "SlackNotificationAction",
                "slack_webhook": slack_webhook,
                "notify_on": "failure",
                "renderer": {
                    "module_name": "great_expectations.render.renderer.slack_renderer",
                    "class_name": "SlackRenderer",
                },
            },
        })

    return Checkpoint(
        name="master_checkpoint",
        run_name_template="master-validation-%Y%m%d-%H%M%S",
        data_context=context,
        batch_request=None,  # Will be overridden per validation
        expectation_suite_name=None,  # Will be overridden per validation
        action_list=actions,
    )


def register_all_checkpoints(context, slack_webhook: str = None) -> Dict[str, Checkpoint]:
    """Register all checkpoints with the context."""
    checkpoints = {
        "odds_snapshots_checkpoint": create_odds_checkpoint(context, slack_webhook),
        "picks_checkpoint": create_picks_checkpoint(context, slack_webhook),
        "props_checkpoint": create_props_checkpoint(context, slack_webhook),
        "weather_checkpoint": create_weather_checkpoint(context, slack_webhook),
        "injuries_checkpoint": create_injuries_checkpoint(context, slack_webhook),
        "master_checkpoint": create_master_checkpoint(context, slack_webhook),
    }

    for name, checkpoint in checkpoints.items():
        try:
            context.add_or_update_checkpoint(checkpoint)
            logger.info(f"Registered checkpoint: {name}")
        except Exception as e:
            logger.warning(f"Failed to register checkpoint {name}: {e}")

    return checkpoints


def run_validation_suite(
    context,
    checkpoint_names: List[str] = None,
    slack_webhook: str = None,
) -> Dict[str, Any]:
    """Run a suite of validation checkpoints."""
    if checkpoint_names is None:
        checkpoint_names = [
            "odds_snapshots_checkpoint",
            "picks_checkpoint",
            "props_checkpoint",
            "weather_checkpoint",
            "injuries_checkpoint",
        ]

    results = {
        "timestamp": datetime.utcnow().isoformat(),
        "checkpoints": {},
        "overall_success": True,
        "failures": [],
    }

    for name in checkpoint_names:
        try:
            checkpoint = context.get_checkpoint(name)
            result = checkpoint.run()
            
            results["checkpoints"][name] = {
                "success": result.success,
                "run_id": str(result.run_id),
                "run_time": result.run_time.isoformat() if result.run_time else None,
                "validation_results": [
                    {
                        "expectation_suite_name": vr.meta.get("expectation_suite_name"),
                        "success": vr.success,
                        "statistics": vr.statistics,
                    }
                    for vr in result.list_validation_results()
                ],
            }

            if not result.success:
                results["overall_success"] = False
                results["failures"].append(f"{name}: validation failed")

        except Exception as e:
            results["overall_success"] = False
            results["failures"].append(f"{name}: {str(e)}")
            results["checkpoints"][name] = {"success": False, "error": str(e)}

    return results


def send_slack_alert(
    webhook_url: str,
    message: str,
    color: str = "warning",
    fields: List[Dict] = None,
) -> bool:
    """Send alert to Slack webhook."""
    import requests

    if not webhook_url:
        return False

    payload = {
        "attachments": [{
            "color": color,
            "text": message,
            "fields": fields or [],
            "ts": int(datetime.utcnow().timestamp()),
        }]
    }

    try:
        response = requests.post(webhook_url, json=payload, timeout=10)
        return response.status_code == 200
    except Exception as e:
        logger.warning(f"Slack notification failed: {e}")
        return False


def send_validation_failure_alert(
    webhook_url: str,
    validation_results: Dict,
) -> bool:
    """Send formatted validation failure alert to Slack."""
    if not webhook_url:
        return False

    failed_checkpoints = [
        name for name, result in validation_results.get("checkpoints", {}).items()
        if not result.get("success", False)
    ]

    if not failed_checkpoints:
        return True

    message = f"🚨 *Data Validation Failures* - {len(failed_checkpoints)} checkpoint(s) failed"
    
    fields = []
    for name in failed_checkpoints:
        fields.append({
            "title": name,
            "value": "❌ Failed",
            "short": True,
        })

    return send_slack_alert(
        webhook_url,
        message,
        color="danger",
        fields=fields,
    )