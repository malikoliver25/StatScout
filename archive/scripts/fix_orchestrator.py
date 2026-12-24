import re

# Read the current orchestrator
with open('statscout/agents/orchestrator.py', 'r') as f:
    current = f.read()

# Read the full cycle implementation
with open('/tmp/full_cycle.py', 'r') as f:
    full_cycle = f.read()

# Find and replace the stub _run_daily_picks_cycle method
pattern = r'(    async def _run_daily_picks_cycle\(self\) -> None:.*?)(?=    async def _on_explain_pick)'

replacement = full_cycle

# Find and replace the stub _run_daily_picks_cycle method
new_content = re.sub(pattern, replacement, current, count=1, flags=re.DOTALL)

# Write back
with open('statscout/agents/orchestrator.py', 'w') as f:
    f.write(new_content)
print('Done')
