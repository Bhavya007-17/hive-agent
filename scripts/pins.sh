# Pinned upstream commits and workspace paths. Sourced by other scripts; not executed.
# Every value can be overridden from the environment (used to show the gates rejecting a wrong pin).
HIVE_WS="${HIVE_WS:-$HOME/hive_ws}"
HIVE_REPO="${HIVE_REPO:-https://github.com/eshaqam23/hive.git}"
HIVE_BRANCH="${HIVE_BRANCH:-feature/agent-integration}"
HIVE_COMMIT="${HIVE_COMMIT:-b46e3252734c9b892b7fb4a040e640fbb18435e2}"
SYNAPSE_REPO="${SYNAPSE_REPO:-https://github.com/Corebrum/corebrum-synapse.git}"
SYNAPSE_COMMIT="${SYNAPSE_COMMIT:-6f7b7840e2b3345f66412a0fb800f294cb94667c}"
AGENT="${AGENT:-$HIVE_WS/src/agent}"
HIVE="${HIVE:-$HIVE_WS/src/hive}"
SYNAPSE="${SYNAPSE:-$HIVE_WS/ext/synapse}"
HIVE_DOMAIN_ID=77
# AgenticROS MCP server: the patched build of the pinned Synapse, made by agenticros/build.sh outside the checkout.
AGENTICROS_HOME="${AGENTICROS_HOME:-$HOME/.hive-agenticros}"
AGENTICROS_SERVER="$AGENTICROS_HOME/synapse/packages/synapse-claude-code/dist/index.js"
