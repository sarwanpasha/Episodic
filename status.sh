#!/bin/bash
# Read-only status summary for the episodic_* jobs.
cd "$(dirname "$0")"
echo "== queue"; squeue -u $USER -h -o '%j %t' | grep '^episodic_' | awk '{print $2}' | sort | uniq -c | tr '\n' ' '; echo
squeue -u $USER -h -o '%.9i %.24j %.2t %.9M %R' | grep episodic_ | grep -v ' PD ' | cut -c1-90
echo "== pending reasons"; squeue -u $USER -h -t PD -o '%j %r' | grep '^episodic_' | awk '{print $2}' | sort | uniq -c | tr '\n' ' '; echo
echo "== exits"; grep -H 'RUN_EXIT=' logs/*.log | grep -v echo | sed 's|logs/episodic_||; s|\.log:| |' | awk '{print $2}' | sort | uniq -c | tr '\n' ' '; echo
echo "== problems"; grep -l 'RUN_EXIT=[1-9]\|Traceback\|FAILED\|CANCELLED\|oom_kill\|Killed' logs/*.log 2>/dev/null | sed 's|logs/episodic_||' | tr '\n' ' '; echo
echo "== results"; ls vldb/v2_*.json 2>/dev/null | sed 's|vldb/v2_||; s|\.json||' | tr '\n' ' '; echo
