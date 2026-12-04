# CambiumFabric

Movement recording, replay comparison and live policy duels in Minecraft Java
**26.3**. Client-installed Fabric mod, not a dedicated-server mod. Private
duels require singleplayer; experimental player control can run in multiplayer.
Use a disposable test world.

## Installation

Install JDK 25, Fabric Loader 0.19.5+ and matching Fabric API for Minecraft 26.3.
Close Minecraft, then run from `gpu-sim-minecraft`:

```powershell
$env:MCSIM_MINECRAFT_DIRECTORY = Read-Host 'Minecraft game folder (containing mods)'
.\scripts\build-mod.ps1 -Install -DryRun
.\scripts\build-mod.ps1 -Install
```

The helper does not install Fabric/API. Remove differently named older Cambium
JARs to avoid duplicates, then reopen Minecraft. No particular launcher or instance
name is required. [Game-folder selection](../scripts/README.md#minecraft-folder).

A distribution JAR with a bundled runtime needs no Python installation for local
policy duels. Developers must [build the runtime](AGENTS.md#bundled-inference)
before building that JAR. Runtime bundles are specific to their OS and architecture.

## In-Game Panel

Press **F8** or use `/simmenu` in a world. After the
[one-time local Rosie setup](../rosie/README.md#local-replays-and-duels), the
**Rosie** tab lists runs and syncs policies only, policies plus the latest replay,
or all outputs, with transfer progress. **Library** groups policies by run, with
a checkpoint slider, favorites, and local-only run/policy display names. **Import** adds a
trusted compatible `.pt` checkpoint and its embedded environment without Rosie.
In a private singleplayer world, **Duel** groups environments by source run and
family, and lets you independently select a policy or scripted controller for
each fighter, set the round duration, then start. Synced setups
run locally while offline. **Stop match** keeps Python/PyTorch warm for the next
launch; **Shutdown inference** releases it. **Live** also has pause/resume/reset
and join/leave controls. The debug
HUD places P1 left, P2 right and match status centrally, with health/charge/time
bars and gear icons. Toggle it there or with `/simduel hud`, never the action bar.
Selections, favorites and aliases persist in the game folder. Favoriting a run's
`Latest` follows its latest synced checkpoint; favorite a snapshot to pin it.
Existing commands still work.

## Experimental Player Control

Join a world or server, press **F8**, and import a trusted `.pt` in **Library**.
In **Player**, select the checkpoint and a nearby player, then start. For bow
policies, equip a bow in the main hand and no bow in the offhand. **F10**, opening
a screen, losing focus, death, disconnect, target loss, or an inference failure
stops control. Stopping while drawing attempts to cancel via a hotbar switch;
this has not yet been verified in a multiplayer game and may change your slot or
release a shot. Test with consent in a disposable environment first.

Only movement, jump, sprint, sneak, aim and main-hand bow-use actions are
supported; attack, weapon selection and shield actions are not. Player control
observes your combat state and hotbar, and the target's visible equipment and
shield use. Damage is estimated from held items, and networked values may lag.
The target's selected slot and observed shield disable remain unsupported.
Movement and visible arrows are estimates, and unknown arrow owners or unloaded
required areas stop control. Client information, latency and arbitrary terrain
can differ from training; no multiplayer performance or fidelity is guaranteed.
The server remains authoritative and server rules still apply. The private duel,
replay and Rosie operations remain restricted to private singleplayer worlds.

## Live Policy Commands

Start inference from a trusted checkpoint and leave it running:

```powershell
.\scripts\serve-policy.ps1 -List
.\scripts\serve-policy.ps1
```

In-game, `/simduel arena` starts two policy-driven fighters. `/simduel join`
replaces player 1 with you; `join 2` takes the other slot. `leave` restores your
saved player state. `pause`, `resume`, `reset`, `status` and `stop` control the duel.

To use existing terrain, mark `/simduel pos1` and `/simduel pos2` at the desired
feet positions/look directions, then `/simduel world`. Use a command port argument
to match nondefault inference ports, e.g. `/simduel arena 8768`.

Default inference is CPU at **127.0.0.1:8766**, including GPU-trained checkpoints.
Restart the service to load newer weights. [Full commands and limits](AGENTS.md#live-policy-duels).

### Experimental Bridge

Bridge live play is wired in source but has not been validated in a Minecraft
client. Use only a disposable private singleplayer world without containers or
block entities in the arena. From the `gpu-sim-minecraft` directory, start the separate
structured service with a trusted Bridge checkpoint:

```bash
python -m simulator.training.serve simulator/training/runs/BDuel4/snapshots/building-generated.pt --bridge-protocol
```

Use `/simduel bridge` (or `/simduel bridge 8766`) to build the checkpoint arena
and start two bots. The Live tab also has a Bridge port and connect button.
For synced Bridge checkpoints, open the Duel tab, select **Bridge**, and choose
the checkpoint for each fighter independently. Fighter A supplies the arena,
kits, and match rules; both checkpoints must use matching policy and Bridge
observation layouts. Ordinary Arena and World modes use the scalar adapter.
`/simduel join` and `/simduel join 2` take either seat; `/simduel leave` restores
the participant and returns to bots. The usual pause, resume, reset, status and
stop commands apply. Non-participants can place and break blocks in the arena,
but cannot hit the fighters. Their edits persist across match resets and are
restored when the session stops; block entities and fluids are unsupported.
Joined participants fight and build under the match rules. The HUD shows each
fighter's arrows and refill countdown. Bridge requires its checkpoint arena; existing-world mode
does not accept its protocol. Inference is asynchronous, and repeated stale or
failed requests pause the match. Normal cleanup restores the snapshotted arena
and participant state, but crashes and external world side effects are not a
backup or guaranteed recoverable.

## Rosie Outputs

After [one-time local setup](../rosie/README.md#local-replays-and-duels), use
`/simrosie runs`, `/simrosie replay <run>` or `/simrosie duel <run>` to fetch
artifacts over SSH and play locally. `/simduel join` lets you fight the model;
`/simrosie stop` stops the match but keeps ready inference warm;
`/simrosie shutdown` also terminates the helper. No remote inference server is needed.

## Simulation Playback

```powershell
.\scripts\export-replay.ps1 -ToMinecraft
```

This exports a scripted duel. For learned-policy samples use training's
`-ReplayEvery N -ReplayToMinecraft` instead. In-game:

```text
/simreplay load latest
/simreplay restart
```

`pause`, `resume`, `step`, `reset`, `speed` and `stop` control playback.
`input` runs controls through vanilla mechanics; `absolute` displays recorded
states. `analyze` writes comparison reports under the game's `sim-replays/analysis`.
Share the summary JSON and detailed JSONL together. [Playback reference](AGENTS.md#simulation-playback).

Bridge version-4 replays support absolute playback, including generated terrain,
recorded block edits, scores and cage timing. Pickaxes and remaining block counts
are visualized when kit metadata and recorded edits allow reconstruction; apple
use is not reconstructed. Bridge input playback and analysis are unavailable.
Bridge playback and the experimental live path have not yet been validated in an
actual Minecraft client.

### Later Bridge Client Validation

Use an authorized disposable private world and keep a backup. Record the
Minecraft, Fabric and JAR versions, JAR hash, checkpoint identity, observation
descriptor and inference-service command; restart the client and service after
installing before testing. In both fighter seats, check movement, aiming, melee,
bow, block placement and mining, eating, death and respawn, scoring, cage release,
match end, and reset. Compare the recorded terrain, scores, held items and
block counts in absolute replay, including pause, restart and stop. Verify that
normal cleanup restores the arena and participant state. Save the client and
service logs and record mismatches or unsupported actions rather than treating
headless tests or absolute playback as proof of in-game parity.

## Recording

Press **F9** to start/stop movement capture in the matching floor/wall test world.
Start at rest with jump released. Click the saved CSV path in chat to copy it;
files live in the game's `movement-recordings` folder, not this repository.
[Capture and comparator details](AGENTS.md#recording).

## Safety And Development

Arena modes replace blocks and restore them on normal cleanup, not after crashes.
World mode and human participation do not roll back all world/player side effects.
Do not use valuable worlds. Absolute playback cannot validate physics, and input
playback is diagnostic rather than proof of full client/server parity.

[AGENTS.md](AGENTS.md) holds implementation details, command tables, capture
formats, restoration rules and verification limits. Template license: [CC0](LICENSE).