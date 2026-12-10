# hcsmith

![hcsmith: headless 3D for AI agents, written in Rust. Three props that hcsmith modelled and rendered turn on pedestals.](docs/media/hero.gif)

hcsmith is a headless 3D tool for AI agents, written in Rust. It never opens a window.
An agent uses it from the command line (`hcsmith run`) or as an MCP server (`hcsmith mcp`).
It reads and writes glTF/GLB. All parameters are in metres and degrees, with Z up.
Each op gives one JSON line with the result, so an agent can examine every step.

Ops (`hcsmith ops` gives the full list):

- Core: glTF I/O, `inspect` (quality report), repair (weld, holes, winding, normals), `reduce`, CSG modelling
  (primitives with `tube`, `extrude`, `revolve`, `bevel`, `array`, `extend`, `boolean`), `check` (shells and
  contacts between parts), UV unwrap, `render` and contact sheets, skin weight transfer.
- CSG self-checks: `boolean` reports volume, shells and genus before and after, fixes near-tangent contact, and
  warns when a union fills an earlier cut (`reapply_cuts`). `check` shows parts that only touch or do not reach.
- Plugin crates (Cargo features, all on by default):
  - `cloth`: a port of the Blender Cloth solver, and `drape` for garments on a body.
  - `bake`: high-to-low normal, AO and material passes, and projection retexture.
  - `sculpt`: scripted brush strokes (Blender brush kernels), subdivide, voxel remesh.

## Build

Requirements: a Rust toolchain with edition 2024 (Rust 1.85 or later), a C and C++ compiler, the development files of
libjpeg and libwebp (Debian and Ubuntu: `libjpeg-dev libwebp-dev`), and Python 3.14 for the embedded Python API
(feature `py`; set `PYO3_PYTHON` if `python3` is not 3.14).

```sh
cargo build --release --locked -p hcsmith-cli
# binary: target/release/hcsmith (features cloth, bake, sculpt, py)
# core ops only: add --no-default-features
```

On a shared machine, use `nice -n 10` and a small `-j` value.

## Install

```sh
./install.sh                 # build, then install
./install.sh path/to/hcsmith # install a binary that you built before
```

The script copies the binary to `~/.local/share/hcsmith/hcsmith-<sha12>`. It makes `~/.local/bin/hcsmith` a
symlink to it, and writes `~/.local/share/hcsmith/SPEC.md` (`hcsmith spec all`) and `SHA256`.

## Use

![How it works: an AI agent calls hcsmith run or hcsmith mcp, the ops run, each op prints one JSON line, and the scene saves as GLB.](docs/media/how-it-works.gif)

```sh
hcsmith spec                 # the default agent doc (units, axes, core, cloth, bake and sculpt ops, examples)
hcsmith spec parts rig       # core doc plus the named groups (the default doc names the extended groups)
hcsmith spec all             # every group
hcsmith run script.json      # a JSON op list; one JSON line for each op
hcsmith run -e '{"op":"box","name":"b","size_m":[1,1,1]}'
hcsmith inspect model.glb    # quality report
hcsmith mcp                  # MCP server on stdio (one tool for each op, plus run and spec)
```

An agent must read `hcsmith spec` first. The spec gives the units, the axes, the ops with their parameters,
and worked examples. It names the ops of the extended groups (rig, uv, surface, parts); `hcsmith spec <group>`
gives their text.

## MCP setup

Claude Code (user scope):

```sh
claude mcp add -s user hcsmith -- "$HOME/.local/bin/hcsmith" mcp
```

Codex (`~/.codex/config.toml`):

```toml
[mcp_servers.hcsmith]
command = "/path/to/home/.local/bin/hcsmith"   # use the absolute path of the installed binary
args = ["mcp"]
```

The MCP server keeps the scene in memory between calls. Use the `load` and `save` tools for files.

## Tests

```sh
cargo test --release --locked --workspace
```

The repository has only public test data: generated scenes, and a synthetic ico-sphere bake set with its
Blender oracle outputs (`testdata/bake`). Some tests use private files from a game project (scanned meshes,
garments, skinned characters). These files are not in the repository. The tests look for them in
`HCSMITH_PRIVATE_TESTDATA`, else in `~/.local/share/hcsmith/private-testdata`. When a file is missing, the test
prints `SKIP` and passes. The slow bake parity tests are `#[ignore]`: run them with
`cargo test --release -p hcsmith-bake -- --ignored`.

`tools/validator` is a helper for the Khronos glTF validator (`npm install` in that folder, then
`node validate.mjs out.json file.glb`).

## Benchmark summary

Method: for each of 15 agent job classes, a coding agent did the same task 10 times with hcsmith and 10 times with
headless Blender (`blender -b` with Python). The agent was Claude Code with `claude-haiku-5-5`, effort low. The
agents ran in a sandbox. A script judge examined each output file. Adoption rule: the hcsmith pass rate must be
equal to or more than the Blender pass rate, with equal quality. Speed and tokens come second.

![Benchmark chart (round RC3): pass counts of Blender and hcsmith for the 15 job classes, totals 130/150 and 149/150, agent tokens, agent wall time and memory.](docs/media/benchmark.gif)

| Job class | Blender pass | hcsmith pass |
|---|---:|---:|
| CSG: stepped well, blind shaft | 7/10 | 10/10 |
| CSG: shelf, 2 materials | 10/10 | 10/10 |
| CSG: wheel with spokes | 10/10 | 10/10 |
| CSG prop with bevel and bands | 10/10 | 10/10 |
| CSG building part, arched door | 10/10 | 10/10 |
| CSG union with a torus | 10/10 | 10/10 |
| Repair of a generated (Tripo) mesh | 10/10 | 10/10 |
| Reduce to a triangle budget | 10/10 | 10/10 |
| Inspect (quality report) | 10/10 | 10/10 |
| UV unwrap and checker preview | 10/10 | 10/10 |
| Textured preview render | 9/10 | 10/10 |
| Skin weight transfer | 10/10 | 10/10 |
| High-to-low bake | 4/10 | 10/10 |
| Sculpt: surface fit, no reference object | 0/10 | 10/10 |
| Cloth drape | 10/10 | 9/10 |
| **Total** | **130/150** | **149/150** |

- hcsmith met the rule on 14 of 15 classes. The difference is significant (Fisher p < 0.05) for the bake and
  the sculpt classes.
- Cloth drape: the rule is not met by one run (9/10 against 10/10). The failed run is an agent error: the cloth
  is not on top of the body. No hcsmith op failed.
- Sculpt: this task replaces the scripted sculpt task of the last round. Blender has no surface-fit op and
  hcsmith has one (`fit`). Thus this class shows a real tool difference.
- The agent changed since the last round (before: Codex with `gpt-6-luna`, effort low; totals 69/150 and
  106/150). Both tools passed much more often. This round cannot separate the tool changes from the agent change.
- Agent output tokens over 150 runs: Blender 2,065,628, hcsmith 944,205 (2.2 times fewer).
- Agent wall time over 150 runs: Blender 14,985 s, hcsmith 5,622 s (2.7 times less).
- Speed of the reference jobs (median wall time): hcsmith is 1.4 to 61 times faster on 13 of 14 timed classes.
  Cloth drape is the exception: 41.4 s against 23.2 s wall time, but 42 CPU s against 266 CPU s.
- Memory of the reference jobs: 13 MiB to 318 MiB peak RSS, against 306 MiB to 745 MiB for Blender.

## Code ported from Blender

Parts of hcsmith are ports of Blender 5.2.0 code (GPL-2.0-or-later): the cloth solver and its collision BVH,
the sculpt brush kernels, the voxel remesh (with OpenVDB steps), the bake raster, cage rays, margin and custom
normals, and the triangle overlap test of `inspect`. Each ported function names its Blender source in its doc
comment. The tables in `docs/ported/` (`core.md`, `bake.md`, `cloth.md`, `sculpt.md`) give one row for each
ported part. Parity tests compare hcsmith with Blender outputs.

## Licence

GPL-3.0-or-later. See `LICENSE` for the full text and `THIRD_PARTY.md` for every ported source and dependency
with its licence. The Blender code is GPL-2.0-or-later and the Cycles code is Apache-2.0. Thus the combined
work is GPL-3.0-or-later.
