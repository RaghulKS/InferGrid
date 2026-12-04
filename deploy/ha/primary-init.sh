#!/bin/bash
set -euo pipefail
printf '\nhost replication infergrid all scram-sha-256\n' >> "$PGDATA/pg_hba.conf"
printf "\nsynchronous_standby_names = 'FIRST 1 (infergrid_standby)'\n" >> "$PGDATA/postgresql.conf"
