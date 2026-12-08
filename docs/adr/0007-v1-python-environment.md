# 0007 · V1 Python execution environments

**Status** Accepted for the V1 local CLI and interactive runtime

## Runtime and dependency precedence

V1 supports Linux containers running CPython with flat or `src/` Python workspaces
that import directly from source. The operator's `--image` selects the runtime image.
The default is `python:3.12-slim`. The sandbox checks the actual interpreter against
both `.python-version` and `[project].requires-python`. A two-component
`.python-version` pins major and minor, and a three-component value also pins the
patch. The operator supplies a compatible image when the default cannot satisfy
both inputs. Use an image digest to pin the image independently of a mutable tag.

The declarations are the root `requirements.txt`, the project's PEP 508
`dependencies`, the `test` extra and the `test` dependency group. Group includes
are expanded. Active declarations are cumulative and their markers are evaluated
against the selected runtime. Planner hints do not select Python packages,
versions, images or test runners.

- A dependency-free project can use the default image and unittest.
- When present, `requirements.lock` controls managed setup even with `--image`.
  Each active requirement needs one exact `==` pin and at least one SHA-256 wheel
  hash. Include all active transitive dependencies and test tools. The pins must
  satisfy all active declarations. Oswald verifies the installed dependency
  graph, including requested extras.
- With no supported lock, a dependency-bearing project needs a trusted prepared
  image. Make its dependency environment available through the image's
  `python3` and keep the workspace project itself out of the installed
  distributions. Oswald checks the installed versions against the available
  declarations, verifies the dependency graph and checks runner availability.
  The operator builds and attests the image. Oswald does not read native
  `uv.lock`, `poetry.lock` or Pipfile lock formats to verify that build.
- Managed setup accepts index wheels and local wheelhouses. Requirement
  directives, source distributions, editable installs, and direct URL or Git
  dependencies are outside the V1 managed format. Mixed Python and non-Python
  manifests and declared native-build backends fail setup. V1 runs the workspace
  from source. It does not build or install the workspace project.

The explicit `--python-runner` wins. Otherwise a pytest declaration or recognized
pytest configuration selects pytest, and the default is unittest. Pytest uses
its project configuration, including its test roots. The default unittest
discovery root is `tests/` when present and the workspace root otherwise.
The runtime uses the resolved interpreter and places `src/` on the import path
when present.

## Trust and network

The default online setup can acquire the selected Docker image and fetch
hash-verified wheels from PyPI. Oswald supplies its own pip arguments and
disables pip configuration files. Package metadata cannot select additional
download URLs because managed installs fetch only the validated lock pins.
The Python sandbox starts with an Oswald-selected keepalive and health checks
disabled. Provisioning commands run before repository code and the managed virtual
environment is owned by the container's setup user. The workspace is mounted
read-only throughout Python setup and agent command execution.

`--disable-network` requires a local image and starts the sandbox with no
network. `--wheelhouse` mounts an explicit read-only directory of compatible
wheels. Missing images, wheels and hash mismatches fail setup without retries
that could fetch over the network. The host-side model connection is independent
of sandbox networking.

Before Coder or Tester can run, Docker must confirm the sandbox has no external
network attachments. A failed isolation check ends the setup stage. Test
imports and suite execution take place after the gate.

## Evidence and continuation

The Python setup identity includes the policy version, image ID, interpreter
version and platform, environment input digests, observed package versions,
managed wheel hashes, runner and discovery inputs, and confirmed network state.
It is saved in `run.json` and attached to test evidence. Environment identity is
independent of whether the verified wheels came from PyPI or a local wheelhouse.

Continuation inherits the operator's saved setup options unless explicitly
overridden. Rebuilt environments must match the verified identity, base and
candidate before saved evidence can pass review. Legacy evidence without the
V1 identity is readable and must be regenerated. When a candidate changes its
own environment inputs, establish an updated base before running it through
this policy.
