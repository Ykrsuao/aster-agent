# Archived Microsandbox Assessment

This document is a historical record of Aster's former Microsandbox backend.
Microsandbox is no longer a supported dependency or execution backend. The
current Python sandbox uses the MXC OS-native process sandbox from `aster-mxc`.
See [CONTRIBUTING.md](../CONTRIBUTING.md#platform-support) and
[the ACP sandbox guide](../packages/aster-acp/README.md#sandbox-execution) for
current behavior and setup.

## Historical Scope

The archived work evaluated a hardware-virtualized Linux guest for generated
Python, including persistent worker protocols, workspace mounts, network
policies, resource limits, cancellation, recovery, and ACP integration. Those
results describe the implementation and dependency versions that existed at
the time of the evaluation. They do not define the current support matrix and
should not be used as installation instructions.

The former backend was removed after the project adopted MXC for OS-native
isolation on Linux, Windows, and macOS. The removal deleted the Microsandbox
adapter, its dependency extra, related cache and environment-management code,
and its dedicated CI jobs. Existing changelog entries and upstream assessment
notes remain as historical provenance.

## Historical References

- The former dependency was pinned to `microsandbox==0.7.15` during the last
  supported evaluation.
- Historical validation used isolated `MSB_HOME` directories and the `msb`
  command to inspect guest lifecycle and cleanup.
- Historical Windows checks used WHP-backed Linux guests. Current Windows
  sandbox checks use MXC ProcessContainer and Windows Job Objects.

These references are retained so old test reports and engineering notes remain
interpretable. New code, documentation, CI workflows, and installation scripts
must use MXC terminology and the `sandbox` extra.
