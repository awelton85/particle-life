# Particle Life

![Part of a 2D world of 13.6 million particles](docs/2d-close.jpg)

A native Windows version of <https://najarro.science/pl/>, itself largely based on [this article](https://lisyarus.github.io/blog/posts/particle-life-simulation-in-browser-using-webgpu.html), written in Rust with Vulkan compute and tuned for a Radeon RX 7800 XT.
On that card, at default density, Auto holds 30 fps with about 13 million particles in 2D and 13-16 million in 3D, depending on how they clump.

The picture above is a small part of this world, 13.6 million particles at 32 fps:

![The whole 2D world of 13.6 million particles](docs/2d-whole.jpg)

Inside a 3D world of 13.4 million particles:

![Inside a 3D world of 13.4 million particles](docs/3d.jpg)

## Use

Build it (see below), then run `target\release\ParticleLife.exe`. Choose 2D or 3D, life energy, and a particle count (or Auto), then Start.
Files can also be dropped on the window: settings (`.json`, or a `.yaml` exported from the website), saved worlds (`.plife`), and images.

- **Auto** finds the most particles that hold the chosen frame rate, then keeps adjusting to load and free video memory.
- **A fixed count** above what the card can do in one frame is spread over several frames: the window stays smooth, the simulation runs in slow motion.
- **The world grows** with the count, so density stays the same. Fewer neighbours per particle (lower density or radius) allows more particles.
- The last start settings are kept in `last_settings.json` beside the program. Pictures go to `Pictures\Particle Life`.

Keys and mouse controls are listed at the bottom of the side panel.

## Layout

| Path | What it does |
| --- | --- |
| `shaders/force.comp` | One pass: exact pair forces, integration, energy, walls, counting into the next grid |
| `shaders/scan.comp`, `scatter.comp`, `work.comp` | Sort particles by cell, predict the next step's cost |
| `shaders/splat.comp`, `quad.*`, `final.frag` | Drawing: compute splats below one pixel, quads above, glow and tone mapping |
| `src/sim.rs` | Buffers, step scheduling, Auto |
| `src/app.rs`, `src/ui.rs` | Window, input, panels |
| `src/bin/bench.rs` | Command-line benchmark and physics check |

## Build and check

    cargo build --release                        (needs the Vulkan SDK for glslc)
    target\release\bench.exe --selftest          GPU step against a brute-force double-precision version of the site's formula
    target\release\bench.exe --auto --secs 20    find the maximum without a window

`PL_VALIDATE=1` turns on Vulkan validation.

## Licence

[MIT](LICENSE)
