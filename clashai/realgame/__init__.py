"""Playing a crforge-trained policy in the real game, through ClashRoyaleBuildABot's screen reader.

- `game_facts`: card and unit facts (crforge vocabulary ids, hit points, flags) from BuildABot's
  game data and the model's crforge metadata.
- `screen_obs`: rebuilds crforge's v4 observation and mask from what the screen shows.
- `onnx_model`: runs the exported ONNX policy and picks a play.
- `buildabot_policy`: the BuildABot policy (`ClashAIPolicy`) that ties them together.

See docs/real_game.md.
"""
