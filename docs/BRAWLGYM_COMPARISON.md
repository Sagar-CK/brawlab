# What Brawlgym built

Source inspected: [brawlgym/brawlgym](https://github.com/brawlgym/brawlgym), commit `0686739669c8d19514dab43515dc9bf82bc939db`, October 23, 2026. The reference checkout was read, not executed. No Brawlhalla installation was patched.

Brawlgym provides a programmatic interface to the existing Brawlhalla engine. Its [Match implementation](https://github.com/brawlgym/brawlgym/blob/0686739669c8d19514dab43515dc9bf82bc939db/brawlgym/envs/match.py) connects to an injected game hook and applies inputs for each fighter. It advances a configured number of simulation frames before returning state. It offers capped or uncapped stepping and resets that revive and reposition fighters, with configurable item setup. This is not an arbitrary snapshot/restore system.

Its [default observations](https://github.com/brawlgym/brawlgym/blob/0686739669c8d19514dab43515dc9bf82bc939db/brawlgym/utils/obs_builders/default_obs.py) are numerical features: positions, velocities, fighter conditions, recent actions, items, and stage geometry probes. They are not screenshots. For a project that learns visual encodings, we would need a pixel observation implementation even on the upstream Windows backend.

The package includes pluggable observation builders, action parsers, reward functions, terminal conditions, and state setters. Reward implementations use internal damage, KO, and other game state. The [separate PPO project](https://github.com/brawlgym/brawlgym-ppo) supplies training and multiple game-worker processes.

The [public core directory](https://github.com/brawlgym/brawlgym/tree/0686739669c8d19514dab43515dc9bf82bc939db/brawlgym/core) contains a compiled CPython 3.11 Windows extension. The inspected checkout does not contain the implementation source for that native bridge. The package also distributes a Windows DLL. These cannot be imported into native macOS Python as a normal Python port.

| Capability | Upstream Brawlgym | Our Mac project |
| --- | --- | --- |
| Existing Brawlhalla game | Yes | Intended, live verification pending |
| Internal physics/state access | Through native engine bridge | Unavailable |
| Exact simulation-frame stepping | Implemented through bridge | Unavailable; wall-clock timing only |
| Uncapped simulation | Supported configuration | Unavailable |
| Independent fighter inputs | Sent through fighter-specific engine channels | Logical joint actions implemented; game routing unresolved |
| Pixel observations | Not its default observation builder | Window capture implementation |
| Rewards and endings | Internal state | Visual stock/result templates, not calibrated yet |
| Reset | Revive/reposition, configure items | Configurable result-screen menu recipe, not calibrated yet |
| Self-play learning code | Separate PPO package | Opponent pool and PPO collector/trainer implemented offline |
| World model | Not provided by this environment package | Small recurrent predictor and lookahead baseline implemented |

## Why two-player routing is still an engineering task

The Mac transport can dispatch two disjoint groups of keys during one interval. A game can still see them as one keyboard. Different key names do not create separate input devices. The original [official multi-keyboard announcement](https://store.steampowered.com/news/posts/?appids=291550&enddate=1493244670) specifically described Windows support; it does not establish compatibility with our Mac event delivery.

Live verification must establish whether the Mac game can map our events to independent player slots. If it cannot, we need a suitable device-level or game-engine backend, or a compatible remote Windows game worker. This is not solved by the training code, a larger GPU, or setting a configuration flag. We should establish it before spending money on self-play experiments.
