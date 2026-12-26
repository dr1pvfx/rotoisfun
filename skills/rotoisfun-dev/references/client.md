# Connect a CLI build to an agent

Use one stable absolute executable path for smoke tests and registration. Pick an existing, trusted shots directory that contains the projects, plates and raster sequences the agent should access. Create a dedicated empty directory for a new workspace if requested. Keep the checkout, executables, profiles and secrets outside the writable shot tree.

## Before editing client settings

- Inspect the selected client's existing MCP entries and skill links. Read only the fields needed for registration. Preserve unrelated entries, environment variables and custom launch wrappers. Reuse equivalent settings. Reconcile conflicting settings with the user's intent before replacing anything.
- Use the client's supported settings UI or CLI where available. When editing a file, first retain a private recoverable copy, change only the requested entry and validate the syntax. Avoid printing the full config.
- The transport is **stdio**. Run the application binary directly. The `serve` command opens a separate private browser workspace. Keep stdout of the MCP process reserved for JSON-RPC.

## Example launch

For a client supporting `mcpServers`, merge the inner entry. Replace the three paths with real absolute paths. For offline use remove the two `--backends` arguments. For local adapters insert one pair of `"--register", "NAME=/absolute/path/to/executable"` per adapter before `mcp`.

```json
{
  "mcpServers": {
    "rotoisfun": {
      "command": "/absolute/path/to/rotoisfun",
      "args": ["--threads", "4", "--backends", "/absolute/path/to/profiles.json",
               "mcp", "--root", "/absolute/path/to/shots"]
    }
  }
}
```

Configure any required credentials through the client's protected environment mechanism. Launchers may have a different PATH from a terminal. Verify that FFmpeg, helper interpreters and provider token variables are available to the spawned process without echoing secret values.

## Codex

Check `codex mcp add --help` for the installed client. For a **new** server name use a shell with `BIN`, `PROFILES` and `SHOTS` already set to absolute paths. Omit the backend arguments if unused.

```sh
codex mcp add rotoisfun -- "$BIN" --backends "$PROFILES" mcp --root "$SHOTS"
```

To install the artist and developer skills with a stable checkout on a system supporting symlinks, run this from the checkout. It leaves existing files and links intact.

```sh
skills_dir="${CODEX_HOME:-$HOME/.codex}/skills"
mkdir -p "$skills_dir"
for name in rotoisfun rotoisfun-dev
do
  dest="$skills_dir/$name"
  if [ ! -e "$dest" ] && [ ! -L "$dest" ]; then
    ln -s "$PWD/skills/$name" "$dest"
  fi
done
```

If symlinks are unavailable, copy each complete skill folder into an unused destination in the client’s skill directory. Refresh copied skills when the checkout changes. The executable also embeds the artist workflow for clients without a skill loader.

## Verify

Restart just the affected server or refresh the client. Check tool discovery, call `models` with empty arguments and `guide` with `{"section":"workflow"}`. Compare helper names with the same CLI invocation including every global flag. For an authorized test shot use `inspect` with a path relative to the MCP root. The root must already exist. On failure check the launched executable, working directory, media paths, execute permissions and inherited PATH. If a new session is required and unavailable, report the standalone smoke result separately.
