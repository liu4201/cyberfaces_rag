#!/bin/bash
set -euo pipefail

# --- Configuration ---
DB_NAME="${DB_NAME:-cybertraining}"
TABLE="${TABLE:-course_units}"
# Material summaries written by the CyberFaCES (Laravel) app. Read-only here:
# Laravel owns this table's schema and contents.
SUMMARIES_TABLE="${SUMMARIES_TABLE:-course_unit_summaries}"
# Turn on once the Laravel migration has created the table.
EXPORT_SUMMARIES="${EXPORT_SUMMARIES:-false}"
DATA_DIR="${DATA_DIR:-/data}"
CURRENT_DIR="$DATA_DIR/current"
VERSIONS_DIR="$DATA_DIR/versions"
MAX_VERSIONS=10

RELOAD_SIGNAL="$CURRENT_DIR/.reload"
CHROMADB_DIR="${CHROMADB_DIR:-/data/chromaDB}"
# ---------------------

mkdir -p "$CURRENT_DIR" "$VERSIONS_DIR"

echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] Starting data sync..."

# Test TCP connectivity first
echo "Testing TCP connectivity to $DB_HOST:3306..."
if ! bash -c "echo > /dev/tcp/$DB_HOST/3306" 2>/dev/null; then
    echo "ERROR: Cannot reach $DB_HOST:3306. Check DB_HOST env var and network."
    exit 1
fi
echo "TCP connection OK."

# run_query <sql> <output_file>
# Runs a fixed, read-only SELECT (no user input is interpolated) and writes
# one JSON object per line to <output_file>.
run_query() {
    local sql="$1" out="$2" rc=0
    local err_file="$DATA_DIR/mysqlsh.err"

    MYSQLSH_TERM_COLOR_MODE=nocolor \
    timeout 60 mysqlsh \
        --no-defaults \
        --no-wizard \
        --mysql \
        --sql \
        -u "$DB_USER" \
        "--password=$DB_PASSWORD" \
        -h "$DB_HOST" \
        --database "$DB_NAME" \
        --result-format=ndjson \
        -e "$sql" 2>"$err_file" \
        | { grep '^{' || true; } > "$out" || rc=$?

    echo "mysqlsh exit code: $rc"
    if [ -s "$err_file" ]; then
        echo "--- mysqlsh stderr ---"
        cat "$err_file"
        echo "----------------------"
    fi
    rm -f "$err_file"
    return $rc
}

# install_if_changed <name> <tmp_file>
# Archives the current version and replaces it if the checksum changed.
# Sets CHANGED=1 when a file was replaced.
CHANGED=0
install_if_changed() {
    local name="$1" tmp="$2"
    local current="$CURRENT_DIR/$name" md5_file="$CURRENT_DIR/$name.md5"
    local new_md5 old_md5

    new_md5=$(md5sum "$tmp" | awk '{print $1}')
    if [ -f "$md5_file" ] && [ -f "$current" ]; then
        old_md5=$(cat "$md5_file")
        if [ "$new_md5" = "$old_md5" ]; then
            echo "$name: no changes."
            rm -f "$tmp"
            return 0
        fi
        echo "$name: change detected (old: $old_md5, new: $new_md5)"
    else
        echo "$name: no existing checksum. Treating as new data."
    fi

    if [ -f "$current" ]; then
        local ts
        ts=$(date -u '+%Y%m%d-%H%M%S')
        cp "$current" "$VERSIONS_DIR/$name.$ts"
        echo "Archived $name as $name.$ts"
        local count
        count=$(ls "$VERSIONS_DIR/$name".* 2>/dev/null | wc -l)
        if [ "$count" -gt "$MAX_VERSIONS" ]; then
            ls "$VERSIONS_DIR/$name".* | sort | head -n "$((count - MAX_VERSIONS))" | xargs rm -f
            echo "Pruned old $name versions, keeping $MAX_VERSIONS."
        fi
    fi

    mv "$tmp" "$current"
    echo "$new_md5" > "$md5_file"
    echo "Replaced $current."
    CHANGED=1
}

# 1. Course units (required)
UNITS_TMP="$DATA_DIR/data.jsonl.tmp"
echo "Fetching $DB_HOST/$DB_NAME.$TABLE..."
if ! run_query "SELECT * FROM \`$TABLE\`" "$UNITS_TMP"; then
    rm -f "$UNITS_TMP"
    exit 1
fi
if [ ! -s "$UNITS_TMP" ]; then
    echo "ERROR: $TABLE returned no rows. Aborting to prevent data loss."
    rm -f "$UNITS_TMP"
    exit 1
fi

# 2. Material summaries (optional; an empty table is valid)
SUMMARIES_TMP="$DATA_DIR/summaries.jsonl.tmp"
if [ "$EXPORT_SUMMARIES" = "true" ]; then
    echo "Fetching $DB_HOST/$DB_NAME.$SUMMARIES_TABLE..."
    if ! run_query "SELECT unit_id, summary, generator, updated_at FROM \`$SUMMARIES_TABLE\` ORDER BY unit_id" "$SUMMARIES_TMP"; then
        echo "ERROR: could not export $SUMMARIES_TABLE. Aborting."
        rm -f "$UNITS_TMP" "$SUMMARIES_TMP"
        exit 1
    fi
else
    echo "EXPORT_SUMMARIES is not 'true'; skipping $SUMMARIES_TABLE."
fi

# 3. Install whatever changed
install_if_changed "data.jsonl" "$UNITS_TMP"
if [ -f "$SUMMARIES_TMP" ]; then
    install_if_changed "summaries.jsonl" "$SUMMARIES_TMP"
fi

if [ "$CHANGED" -eq 0 ]; then
    echo "No changes detected. Exiting."
    exit 0
fi

# 4. Clear chromaDB so it gets rebuilt (units + summaries) on reload
if [ -d "$CHROMADB_DIR" ]; then
    rm -rf "${CHROMADB_DIR:?}"/*
    echo "Cleared chromaDB directory: $CHROMADB_DIR"
fi

# 5. Write reload signal for hot-reload watcher
touch "$RELOAD_SIGNAL"
echo "Reload signal written to $RELOAD_SIGNAL"

echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] Data sync complete."
