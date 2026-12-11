---
name: contribute
description: Determine required verification evidence, prepare review summaries, and choose target branches for SpaceCharge.jl changes.
---

# Contributing

Match verification evidence to what changed while following [design philosophy](../design-philosophy/SKILL.md).

| Change type | Required evidence |
| --- | --- |
| Algorithm or computational path, including changes that preserve the API | Applicable physics tests ([test audit](../test-audit/SKILL.md)) and matched baseline versus candidate timings ([benchmarking](../benchmark/SKILL.md)) |
| Public interface | Tests for the affected [public contract](../../../docs/solver-interface.md) |
| Combined changes | Both applicable test and matched benchmark requirements |
| Documentation only | Verify links, paths, symbols, and commands, with no numerical runs required |

Report the revision, commands, and results, including what passed, failed, was skipped, or could not run. For numerical runs, give the Julia version, devices, backends, and precisions exercised. For timings, identify baseline, candidate, and suite revisions, link the records, and give matched full-pipeline medians with units. Report known regressions and accuracy or performance tradeoffs for the maintainer to decide before merge.

Ask the maintainer before expanding scope into unrequested API or physics changes. When publishing a PR, target `dev` for code and docs, and use a separate PR targeting `benchmarks` for official records per the [dashboard guide](../../../dashboard/README.md).
