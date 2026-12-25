# README pictures and clips

Everything here is a capture of the running replay viewer. Ship states, ordnance, damage, HUD
text and commander messages come from the recorded battles; nothing is painted in or retouched.
Framing choices are camera placement, lens and, for `command-net.webp`, a 2× crop of the HUD.
Stills are WebP at quality 88. The clips are 24 fps MP4s, and the ones that play inside the root
README also exist as animated WebP (12 fps).

## Re-shoot them

```bash
uv run playwright install chromium
uv run python scripts/render_readme_media.py --out docs/images/readme                  # all of it
uv run python scripts/render_readme_media.py --out /tmp/try hero clip-guns             # only these
uv run python scripts/render_readme_media.py --out /tmp/try --list                     # the names
```

[`scripts/render_readme_media.py`](../../../scripts/render_readme_media.py) holds the recording,
battle time and camera of every picture and clip. It needs a graphics card (Linux or WSL2 with
`xvfb`) and `ffmpeg`; `--software` works without a card but takes minutes per clip second.
[`capture-helpers.js`](capture-helpers.js) holds the few framing helpers it calls in the page.
They only use the viewer's own API. `tests/test_readme_media.py` checks that the README, the
script and this folder name the same files.

Frames are a function of battle time, so a re-shoot on the same viewer gives the same picture.
The two live screens are the exception: they come from `scripts/fake_live_server.py` replaying a
recording through the live endpoints, so their timers differ from run to run.

## Hull scale

The viewer draws hulls at their real size up close by default. These pictures use
`scale=cinematic` instead (every hull about 60 times oversize), and the root README says so where
it changes what you see: `hull-lineup`, `torpedo-salvo`, `blast-shell`, `fleet-battle`,
`fittings-hud`, `command-net`, `intent-consequence`, `draft-splash`, `live-deliberation`.

## Recordings

The script reads from `visualizer/public/recordings/`, which Git ignores. Copy these there from
`data/recordings/`: `showcase_fleet_battle`, `showcase_gun_duel`, `p5_plume2_launch_showcase`,
`terminal_burn_demo`, `opus_vs_sol_relay`, `sonnet_vs_qwen_relay`, `intent_qwen_gptoss` (all
`.json.gz`).

| Staged as | Used for | Source |
| --- | --- | --- |
| `p5_sonnet5_vs_sonnet55_d.json` | `damage-bow` | [battle d](../../../data/recordings/p5_sonnet_battles_20261116/p5_sonnet5_vs_sonnet55_d/battle_claude_sonnet_5_vs_claude_sonnet_5_5_20261116_003206.json.gz), an LLM fleet battle of November 16, 2026 ([findings](../../pass-5-findings.md)) |
| `p5_sonnet55_vs_sonnet5_c.json` | `damage-mounts`, `damage-cookoff` | [battle c](../../../data/recordings/p5_sonnet_battles_20261116/p5_sonnet55_vs_sonnet5_c/battle_claude_sonnet_5_5_vs_claude_sonnet_5_20261116_001820.json.gz) of the same day |
| `p5_damage_demo.json`, `p5_plume_demo.json` | `blast-shell`, `fittings-hud`; `plume-wash` | Seeded battles; commands in [`pass-5-recording-additions.md`](../../pass-5-recording-additions.md) |
| `p4c_vfix_showcase_s0.json`, `p4c_vfix_showcase_s7.json` | `hero`, `drives`; `torpedo-salvo` | Free draft battles on the pass-4 engine (commit `19d5287`): `scripts/run_draft_battle.py --auto-draft --no-admirals --trace --seed 0 --budget 200 --time-limit 420` (and `--seed 7`) |
| `sonnet5_vs_dsv41flash_150pt_20260926.json` | `fleet-battle`, both live screens | Live run of Claude Sonnet 5 against DeepSeek V4.1 Flash, September 26, 2026 |
| `p4_new_flash_mirror_150pt.json` | `command-net` | DeepSeek V4.1 Flash mirror match on the pass-4 engine |
| `det_orbital_approach.json.gz` | `relay-station` | Any `--approach` battle works |
| `rcs_showroom.json` | `hull-lineup` | Empty stage: any recording works, the ships are placed far from its fleets |

Later engine changes can alter a seeded battle, so running its command today may give a different
fight with different times. `dying-hulk.png` and `orbital-relay-3d.png` are older captures that
the README no longer shows.
