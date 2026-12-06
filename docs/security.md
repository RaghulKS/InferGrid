# Security and operational boundaries

The supported baseline is a trusted single operator and trusted worker runtime.
Bearer authentication is required outside explicit loopback-only development.
Networked traffic requires TLS or an approved private encrypted tunnel. Use a
cryptographically random service token, distribute it as a secret and rotate it
when access changes. A shared token is not multi-tenant authorization or per-worker
attestation; those require a separate identity design.

Artifacts are immutable, checked against declared integrity/size, resolved below
an approved root and rejected for unsafe serialization or external references.
Native model parsers are not a hostile-code sandbox. Limit file sizes, tensor
dimensions, message sizes, queue capacity, job deadlines and retries. Operator
artifact storage is trusted and read-only to workers. Do not run remote model code.

Containers run without root, privilege escalation or Linux capabilities. Kubernetes
credentials are not mounted, services are private, resources are bounded and the
namespace has restricted pod security. NetworkPolicy protection requires a CNI
that enforces it. Secrets, keys, private cluster topology and raw remote logs stay
outside Git. GPU images still require driver/runtime/hardware compatibility checks.

CI scans dependencies and committed history; scanner execution must be observed
before reporting a clean scan. Dependency scanning is a point-in-time check, not
a guarantee. Do not publish unreviewed private metadata in benchmark artifacts.

The full-history scan initially flagged 122 source-file SHA256 values whose JSON
keys contain `api.py`. `.gitleaks.toml` retains all default rules and adds one
exception requiring both a provenance JSON path and an exact source-filename /
64-hex-digest line. Credential fields receive no exception. A generated synthetic
credential still triggers the default detector; the full retained history then
passes. Raw benchmark observations were preserved.

## Recorded GPU dependency findings

The exact GPU environment audit reported three records representing two unique
setuptools advisories: [medium macOS sdist exclusion bypass](https://github.com/advisories/GHSA-h35f-9h28-mq5c)
and [low Windows legacy wheel path escape](https://github.com/advisories/GHSA-xmj3-9gf7-h52w).
vLLM 0.34.0 requires setuptools<81 on Python>3.11; the fixes require83/84.1.
The validated Linux inference run uses neither affected packaging path. These are
reported residual dependency findings, not a clean GPU audit or a patched setuptools
claim. Do not reuse that environment for untrusted package builds/installations.
Upgrade when the upstream runtime supports fixed setuptools. No high/critical
finding was identified in this recorded advisory check. The locked CPU/dev audit
reported no known vulnerabilities. See benchmarks/results/validation/gpu-dependency-audit.json.
