# 001: Single control plane with SQLite WAL

Use standard-library SQLite to keep a reproducible deployment small. Transactional
claims, session fencing, durable events and reservation accounting live together.
Use local disk and a single replica. This sacrifices horizontal control-plane
scaling and automatic failover. Move to PostgreSQL row locking when those are
required; do not put the SQLite file on shared network storage.
