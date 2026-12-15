# Implementation overview

The project separates serving engines, routing, rollout decisions, research supervision, scheduler adapters, recording/replay and coding-task execution. Matching hardware and warmed A/A evidence establish a baseline. An independently measured frozen candidate requires human approval before production changes.

Runtime-specific setup belongs to the LSF and Kubernetes launchers. Shared HTTP and scheduler APIs keep deployment logic independent of performance gates. Resource ownership is explicit, and credentials/configuration are operator inputs. Public distribution includes source and generic instructions, with no deployment history or runtime artifacts.
