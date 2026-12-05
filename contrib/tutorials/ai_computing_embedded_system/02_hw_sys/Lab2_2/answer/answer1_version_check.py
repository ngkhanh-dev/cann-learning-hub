"""
Review Question 1 Reference Answer: Why does the self-check script prioritize reading the installation info file rather than calling acl.get_version()?

Explanation:
    The installation info file (ascend_toolkit_install.info) is written directly
    during CANN installation and contains the exact version number (e.g., 8.0.0, 9.0.0),
    making it the most authoritative version source.

    In contrast, acl.get_version() returns the runtime library version, which uses
    a tuple mapping mechanism:
    - First tuple element 1 corresponds to CANN 6.x
    - First tuple element 2 corresponds to CANN 7.x
    - ...
    This mapping is unintuitive and prone to ambiguity.

    Therefore, prioritizing the installation info file yields more accurate and
    intuitive version information.
"""

print("Review Question 1 Answer:")
print("Reasons the self-check script prioritizes reading the installation info file:")
print("  1. The installation info file is written directly at install time, with an exact and intuitive version number (e.g., 9.0.0)")
print("  2. acl.get_version() uses a tuple mapping mechanism, making version information unintuitive")
print("  3. The installation info file does not depend on loading the runtime library and can be read even when ACL is not initialized")
