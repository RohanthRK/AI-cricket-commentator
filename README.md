# AI Cricket Commentator

Low-latency, low-cost, event-driven AI cricket commentator designed for live broadcasts and cricket video games.

## Architecture (Fast & Low Cost)

1. **Tier 0 — Local Event Gate (`app/perception/change_detector.py`)**:
   - Captures only the cropped scoreboard ROI via `mss` (~4 FPS, < 2ms CPU).
   - Ignores 90–95% of idle frames; waits for broadcast animations (`4`, `SIX`, `OUT`) to settle before emitting.
   - Maintains a lightweight RAM ring buffer (`FrameRingBuffer`) of recent downscaled frames so boundaries and wickets can include visual shot/dismissal context without continuous vision API calls.
2. **Tier 1 — Hybrid Local ML OCR + Deterministic Cricket Brain (`app/perception/` & `app/cricket/`)**:
   - **Fast local path (`~25–500ms`, `$0`)**: 3-pass local reading via `WinOCR` → high-contrast `CLAHE WinOCR` → `RapidOCR (PP-OCRv4 ONNX)` once locked onto the match.
   - **Cloud Vision fallback**: Used on initial lock-on (`MATCH_INIT`) to extract team/player names or if local OCR cannot read both score and overs.
   - `CricketStateTracker` tracks runs, wickets, overs, CRR/RRR, chase equations, partnerships, milestones, and filters transient OCR glitches before emitting events.
3. **Tier 2 — Two-Speed Streaming Commentary + Emotional GPU Voice (`app/commentary/` & `app/tts/`)**:
   - **Play-by-Play**: Pure-text streaming (~350–750ms) directly into TTS.
   - **Tactical Analyst**: Runs asynchronously on wickets, milestones, and over completions with action keyframes.
   - **Voice**: **Qwen3-TTS (`faster-qwen3-tts`)** streaming via CUDA graphs on your NVIDIA RTX GPU with dynamic natural-language emotion instructions (`instruct`) for real stadium excitement on boundaries & wickets, plus local `Kokoro-82M` / `Edge-TTS` fallbacks.

## Setup

1. Copy `.env.example` to `.env` and add your API key (`GEMINI_API_KEY` recommended for lowest cost & fastest speed):
   ```powershell
   copy .env.example .env
   ```
2. Pick the target window (e.g., Chrome, Edge, VLC, Cricket 24) and select the scoreboard region (saved automatically to `config/settings.yaml`):
   ```powershell
   .\.venv\Scripts\python.exe -m app.main --select-region
   ```
   - Capture uses coordinates relative to the selected window and **automatically pauses** whenever that window is minimized or covered by another window.
   - Make sure **score, wickets, and overs** are all inside your selected box!
3. Verify your cropped scoreboard reads cleanly (saves `logs/test_roi.jpg` and prints extracted JSON):
   ```powershell
   .\.venv\Scripts\python.exe -m app.main --test-roi
   ```
4. Run the live commentator (add `--debug` to see every vision trigger & save `logs/last_scoreboard.jpg`):
   ```powershell
   .\.venv\Scripts\python.exe -m app.main
   ```

## Testing & Video Replay

- **Built-in T20 simulation** (with spoken audio, or add `--no-tts` for text-only):
  ```powershell
  .\.venv\Scripts\python.exe -m app.main --simulate
  ```
- **Test on a recorded cricket video**:
  ```powershell
  .\.venv\Scripts\python.exe -m app.main --video path\to\match.mp4 --speed 1.0 --debug
  ```
- **Run automated unit tests**:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```
