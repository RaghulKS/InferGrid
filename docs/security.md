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
