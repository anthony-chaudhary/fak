# AST-Based LLM-Ergonomics Linting with a Justified Baseline

Automated code-ergonomics checks keep a growing codebase readable and maintainable for both human reviewers and coding agents without breaking existing code on day one.

## Core Mechanism

1. **Structural AST Rules:** Enforce deterministic limits on:
   - Maximum control-flow nesting depth
   - Maximum positional arguments before requiring explicit options/structs
   - Module-level mutable state
   - Duplicate type names across packages
   - Oversized config structs/models
   - Error/exception messages lacking actionable context
2. **Justified-Violation Baseline:**
   - Grandfathered existing violations live in a committed baseline keyed by `(check, file, qualname)` — **excluding line numbers** so unrelated edits above a violation do not re-trigger CI.
   - Repeated call-site violations within the same function are disambiguated with an occurrence suffix (`#N`) so a newly added sibling cannot inherit an existing exemption.
   - Architectural exceptions (deliberate design choices rather than pending debt) are separated from the debt baseline and require an explicit written rationale.
3. **CI Gate:** Fail builds only on *new* violations not present in the baseline or intentional-exception table, while allowing the baseline to shrink as debt is retired.
