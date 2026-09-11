#!/usr/bin/env bash
# install_hooks.sh
#
# Installs the repository's read-only pre-commit hook into .git/hooks/.
# Run once after cloning:
#
#   bash scripts/install_hooks.sh
#
# The hook calls .claude/hooks/no_orders.py --staged, which checks only
# *added* lines in the staged diff for order-placement API calls and
# blocks the commit if any are found.
#
# We write directly to .git/hooks/ rather than using core.hooksPath because
# the latter is not set in this repo.  The .git/ directory cannot itself be
# committed, so this script is the installation mechanism.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
HOOK_FILE="$REPO_ROOT/.git/hooks/pre-commit"
HOOK_SCRIPT="$REPO_ROOT/.claude/hooks/no_orders.py"

if [ ! -f "$HOOK_SCRIPT" ]; then
    echo "ERROR: $HOOK_SCRIPT not found.  Have you cloned the full repo?" >&2
    exit 1
fi

# Write the pre-commit shim (always overwrite to pick up updates)
cat > "$HOOK_FILE" <<'HOOKEOF'
#!/usr/bin/env bash
# Pre-commit hook installed by scripts/install_hooks.sh
# Checks staged changes for order-placement API calls.
set -euo pipefail
REPO_ROOT="$(git rev-parse --show-toplevel)"
python "$REPO_ROOT/.claude/hooks/no_orders.py" --staged
HOOKEOF

chmod +x "$HOOK_FILE"

echo "✓ Pre-commit hook installed at $HOOK_FILE"
echo "  It will block commits that add order-placement API calls."
echo "  To uninstall: rm $HOOK_FILE"
