#!/bin/bash
set -euo pipefail
mkdir -p "$PGDATA"
chown postgres:postgres "$PGDATA"
chmod 700 "$PGDATA"
if [ ! -s "$PGDATA/PG_VERSION" ]; then
  until gosu postgres pg_basebackup \
    --dbname="host=${INFERGRID_UPSTREAM:-primary} user=infergrid application_name=${PGAPPNAME:-infergrid_standby}" \
    --pgdata="$PGDATA" --write-recovery-conf --wal-method=stream --checkpoint=fast; do
    sleep 1
  done
fi
exec /usr/local/bin/docker-entrypoint.sh postgres
