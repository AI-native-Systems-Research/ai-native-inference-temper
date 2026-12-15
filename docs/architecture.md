# Architecture

```mermaid
flowchart LR
  U[Clients and coding agents] --> G[Gateway]
  G --> A[Serving GPU A]
  G --> B[Serving GPU B]
  R[CPU researcher] --> S[Runtime scheduler]
  S --> C[One development GPU]
  C --> E[Repeat-validated evidence]
  E --> H[Human review]
  H --> G
```

LSF and Kubernetes adapters share the controller and measurement protocol. LSF uses local engines in its production job; Kubernetes uses independent engine RPCs. Research execution, credential handling and scheduler ownership are separate from inference routing and manual candidate approval. Shared source/models are immutable inputs; private run artifacts retain requests, benchmarks, evidence and decisions.
