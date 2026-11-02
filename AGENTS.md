# Agent rules — L0 Draft Engine

## Contracts (CONTRACTS.md)

- CONTRACTS.md lists this repo's numbered user-facing rules (`C-…`); each names the tests that guard it, named `contract <ID>: …`.
- Never change, weaken, skip, or delete a `contract` test or a CONTRACTS.md rule without the user's explicit approval in the conversation. A failing contract test means the code is wrong until the user says otherwise; "make the tests pass" is not approval.
- If a bug fix or feature conflicts with a rule, stop and ask the user before changing behaviour. Do not narrow a rule or its test to fit a fix.
- Every behaviour change lists the affected rules in its commit message (`Contracts: C-ESC-1, C-TEXT-1`, or `Contracts: none`).
- A new user-facing guarantee is added as a rule plus a `contract` test in the same commit.
