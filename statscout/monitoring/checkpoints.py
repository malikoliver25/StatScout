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
    if not GX_AVAILABLE:
        logger.warning("Great Expectations not available (great_expectations not installed)")
        return None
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
            data_connector_name="odds_connector",
            data_asset_name="odds_snapshots",
        ),
        expectation_suite_name="odds_snapshots_suite",
        action_list=actions,
    )


def create_picks_checkpoint(context, slack_webhook: str = None) -> Checkpoint:
    """Create checkpoint for picks validation."""
    if not GX_AVAILABLE:
        logger.warning("Great Expectations not available (great_expectations not installed)")
        return None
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
    if not GX_AVAILABLE:
        logger.warning("Great Expectations not available (great_expectations not installed)")
        return None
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
            data_asset_name="props",
        ),
        expectation_suite_name="props_suite",
        action_list=actions,
    )


def create_weather_checkpoint(context, slack_webhook: str = None) -> Checkpoint:
    """Create checkpoint for weather validation."""
    if not GX_AVAILABLE:
        logger.warning("Great Expectations not available (great_expectations not installed)")
        return None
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
    if not GX_AVAILABLE:
        logger.warning("Great Expectations not available (great_expectations not installed)")
        return None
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
    if not GX_AVAILABLE:
        logger.warning("Great Expectations not available (great_expectations not installed)")
        return None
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
        batch_request=BatchRequest(
            datasource_name="statscout_sqlite",
            data_connector_name="master_connector",
            data_asset_name="master",
        ),
        expectation_suite_name="master_suite",
        action_list=actions,
    )


def register_all_checkpoints(context, slack_webhook: str = None) -> Dict[str, Checkpoint]:
    """Register all checkpoints with the data context."""
    if not GX_AVAILABLE:
        logger.warning("Great Expectations not available (great_expectations not installed)")
        return None
    checkpoints = {
        "odds": create_odds_checkpoint(context, slack_webhook),
        "picks": create_picks_checkpoint(context, slack_webhook),
        "props": create_props_checkpoint(context, slack_webhook),
        "weather": create_weather_checkpoint(context, slack_webhook),
        "injuries": create_injuries_checkpoint(context, slack_webhook),
        "master": create_master_checkpoint(context, slack_webhook),
    }
    return checkpoints


def run_validation_suite(
    context,
    checkpoint_name: str,
    batch_list: List[BatchRequest],
    slack_webhook: str = None,
) -> Dict[str, Any]:
    """Run a validation suite using a specific checkpoint."""
    if not GX_AVAILABLE:
        logger.warning("Great Expectations not available (great_expectations not installed)")
        return {"error": "Great Expectations not available"}
    try:
        checkpoint = getattr(context, checkpoint_name)
        result = checkpoint.run(batch_list=batch_list)
        return {"success": True, "result": result}
    except Exception as e:
        logger.error(f"Validation suite failed: {e}")
        return {"error": str(e)}


def send_slack_alert(webhook_url: str, message: str) -> bool:
    """Send alert to Slack webhook."""
    try:
        import requests
        response = requests.post(webhook_url, json={"text": message})
        return response.status_code == 200
    except Exception as e:
        logger.error(f"Failed to send Slack alert: {e}")
        return False


def send_validation_failure_alert(slack_webhook: str, checkpoint_name: str, result: Dict) -> bool:
    """Send alert for failed validation."""
    message = f"Validation failed for {checkpoint_name}"
    return send_slack_alert(slack_webhook, message)
