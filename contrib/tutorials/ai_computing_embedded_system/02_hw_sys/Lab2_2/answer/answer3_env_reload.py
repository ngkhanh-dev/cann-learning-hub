"""
Review Question 3 Reference Answer: Why must you reopen the terminal after an upgrade for the new environment variables to take effect?

Explanation:
    The environment variable script (set_env.sh) modifies /etc/profile.d/ascend_env.sh.
    Scripts under /etc/profile.d/ are loaded and executed by /etc/profile only once
    when a terminal session starts.

    Already-open terminals do not reload profile files, so:
    - Environment variables in an old terminal still point to the old CANN paths
    - You must open a new terminal so it reloads the profile and applies the new environment variables

    Alternatively, you can manually run `source /etc/profile` in the current terminal to reload it.
"""

import os

print("Review Question 3 Answer:")
print("Reasons you must reopen the terminal after an upgrade:")
print("  1. The environment variable script modifies /etc/profile.d/ascend_env.sh")
print("  2. Scripts under profile.d are loaded only once when a terminal starts")
print("  3. Already-open terminals do not reload the profile")
print("  4. Solution: Reopen the terminal, or manually run `source /etc/profile`")
print()
print("Example current environment variables:")
for key in ['ASCEND_HOME_PATH', 'ASCEND_TOOLKIT_HOME', 'ASCEND_OPP_PATH']:
    print(f"  {key} = {os.environ.get(key, 'Not set')}")
