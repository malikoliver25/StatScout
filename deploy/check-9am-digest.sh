#!/bin/bash
# one-shot check: did the 9am digest land on time after the slot shift?
{
  echo "=== 9am digest check $(date '+%F %T %Z') ==="
  grep "=== slot" /Users/malikoliver/statscout/logs/launchd.log | tail -3
  grep "STATSCOUT RESULT" /Users/malikoliver/statscout/logs/launchd.log | tail -2
  echo "--- telegram log tail ---"
  tail -5 /Users/malikoliver/statscout/logs/telegram.listener.out.log
} >> /Users/malikoliver/statscout/logs/9am-check.log 2>&1
