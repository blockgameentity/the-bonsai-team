#!/usr/bin/env bash
# Install the bonsai-team renai plugin into ~/.renai/plugins (or $RENAI_HOME/plugins).
#
# The source is the repository's own project plugin root, `.renai/plugins/bonsai-team`:
# renai loads that directly when you work in this checkout, and this script installs the
# same file for every project.
#
#   scripts/install-renai-plugin.sh            # copy the plugin, print the approval to add
#   scripts/install-renai-plugin.sh --approve  # also append the approval to settings.toml
#
# renai activates a user-installed plugin into every run whose model matches its `models`
# patterns (`*bonsai*`), with only the permissions the operator approved in the global
# settings file. Without the approval the plugin loads but cannot spawn workers.
set -euo pipefail
cd "$(dirname "$0")/.."
home="${RENAI_HOME:-$HOME/.renai}"
dest="$home/plugins/bonsai-team"
settings="$home/settings.toml"
approval='[plugins.approve]
bonsai-team = ["swarm_spawn", "swarm_message", "workspace_read", "git_read"]'

mkdir -p "$dest"
install -m 0644 .renai/plugins/bonsai-team/init.luau "$dest/init.luau"
echo "installed: $dest/init.luau"

if [ "${1:-}" = "--approve" ]; then
  if [ -f "$settings" ] && grep -Eq '^\[plugins(\.approve)?\]' "$settings"; then
    echo "settings.toml already has a [plugins] section; add this under it by hand:" >&2
    printf '%s\n' "$approval" >&2
    exit 1
  fi
  cp -p "$settings" "$settings.bak" 2>/dev/null || true
  printf '\n%s\n' "$approval" >> "$settings"
  echo "approved in $settings (previous copy: $settings.bak)"
else
  echo
  echo "To let it spawn workers, add this to $settings (or rerun with --approve):"
  printf '%s\n' "$approval"
fi
