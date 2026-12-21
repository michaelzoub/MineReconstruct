# Showcase video

## Side-by-side robot build

The Apple Cotai test is the reference for this format. See
[the finished 4K clip](apple_cotai_robot_build_judge_4k.mp4) if the local export is available.

- **Left panel** — Hold the run’s original reference photo still for the entire build. Use the highest-resolution copy of the same photo, fit it without cropping, and preserve its aspect ratio. The Apple Cotai source lives in [the run directory](../bench/eval_runs/prime_full33_v015/moonshotai__kimi-k3/popular_interiors_easy_apple_cotai_bamboo/reference.jpg). Its native resolution is 1600 × 900.
- **Right panel** — Record a robot-skinned player placing the schematic’s actual blocks. Open close enough to see the robot and the held block, then use an interior view that shows the materials accumulating. Group the time-lapse into recognizable stages such as the floor, furniture, perimeter walls, planting, and roof.
- **Placement effect** — Add a brief cyan particle sweep to representative new blocks. At 30 fps, emit the effect across nine output frames (about 0.3 seconds). Keep the actual block textures readable throughout the build.
- **Finish** — Let the completed interior settle in the same split-screen layout, then fade out. The Apple Cotai example is 7.3 seconds and consists of the build and its finished view.

Use equal-width panels centered on a dark 16:9 canvas. The Apple Cotai edit uses a 3840 × 2160 export to retain detail in the reference panel. For the judge-overlay variant, fade in a low-opacity card centered near the bottom at about 60% of the clip. Use the run’s actual aggregate score and a concise summary of its rationale from `rewards.json` under `multimodal_judge`. Apple Cotai shows Gemma 4’s **7.2/10** at about **4.4 seconds**.

### Capture and edit

[record_robot_build.py](record_robot_build.py) stages and captures the Minecraft build. It uses [builder_bot.mjs](builder_bot.mjs) for the player and generates the resource pack with the robot skin. For another interior, adapt its material groups and camera path to that run’s schematic.

The current recorder exports the 219-frame, build-only comparison directly. The pack supplies the beige CRT robot skin and a cyan wireframe model. Selected placements share the same coordinates for the preview, the robot’s aim, and the real block. The preview appears for up to seven output frames before placement, with a glint just before the handoff and for five frames afterward. Slabs, bamboo, upright rods, and pressure plates get a guide sized to their shape. See [the CRT robot placement edit](apple_cotai_crt_robot_placement_4k.mp4) if the local export is available.

Match the judge overlay to the benchmark viewer’s model tag (`.sel-tag-model` in [the viewer](../bench/viewer/index.html)). Use a slightly translucent pale sage background (`#eaf0ea`), dark green monospace text (`#2a5237`), and subtly rounded corners.
