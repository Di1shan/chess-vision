# Chess Vision (draft)

Personal project, work in progress: chess move suggestions on Meta Ray-Ban Display glasses.

- Pinch on the Neural Band: the glasses take a photo of the board (a physical board or a screen).
- A server on the Mac reads the position (Apple Vision + a small trained recogniser),
  asks Stockfish, and sends back mini-boards that the glasses show.

Layout:

- `chess_vision/` — board finding, piece recognition, game following, training, lens pictures
- `scripts/glasses_server.py` — the Mac server the glasses talk to
- `mac/` — Mac app (SwiftUI) that runs the server and shows what's going on
- `ios/` — iPhone app (Meta Wearables Device Access Toolkit): glasses camera, display, Neural Band
- `tests/` — `python -m unittest`

Photos, calibration and trained models are personal and not in this repository.
