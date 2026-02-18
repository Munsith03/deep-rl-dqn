from pathlib import Path
from typing import List, Dict, Any, Optional
import json
import io
import time

from eval_runner import evaluate_policy, run_one_episode, iter_episode_frames

from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse
from PIL import Image


app = FastAPI(title="DQN Monitor API", version="1.0")

# Allow Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

METRICS_PATH = Path("outputs/metrics.jsonl")
MODELS_DIR = Path("outputs/checkpoints")


def read_metrics(limit: int = 2000) -> List[Dict[str, Any]]:
    if not METRICS_PATH.exists():
        return []

    text = METRICS_PATH.read_text(encoding="utf-8").strip()
    if not text:
        return []

    lines = text.splitlines()[-limit:]
    out: List[Dict[str, Any]] = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def filter_by_algo(items: List[Dict[str, Any]], algo: Optional[str]) -> List[Dict[str, Any]]:
    if not algo:
        return items
    return [x for x in items if str(x.get("algo", "")).lower() == algo.lower()]


@app.get("/")
def root():
    return {"message": "DQN Monitor API running. Go to /docs"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics(limit: int = 2000, algo: Optional[str] = None):
    items = read_metrics(limit=limit)
    items = filter_by_algo(items, algo)
    return {"items": items}


@app.get("/latest")
def latest(algo: Optional[str] = None):
    items = read_metrics(limit=5000)
    items = filter_by_algo(items, algo)
    return items[-1] if items else {}


@app.get("/models")
def models(algo: Optional[str] = None):
    if not MODELS_DIR.exists():
        return {"models": []}

    files = sorted([p.name for p in MODELS_DIR.glob("*.pt")])
    if algo:
        files = [f for f in files if algo.lower() in f.lower()]
    return {"models": files}


@app.get("/eval")
def eval_endpoint(
    episodes: int = Query(10, ge=1, le=500),
    algo: str = Query("double_dqn"),
    env_id: str = Query("CartPole-v1"),
    seed: int = Query(123),
):
    try:
        return evaluate_policy(algo=algo, episodes=episodes, env_id=env_id, seed=seed)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Eval failed: {e}")


@app.post("/run-one")
def run_one_endpoint(
    algo: str = Query("double_dqn"),
    env_id: str = Query("CartPole-v1"),
    seed: Optional[int] = Query(None),
):
    try:
        return run_one_episode(algo=algo, env_id=env_id, seed=seed)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Run-one failed: {e}")


# ---------------------------------------------------------
# ✅ Browser Play
# ---------------------------------------------------------
@app.get("/play", response_class=HTMLResponse)
def play_page():
    return """
    <html>
      <head>
        <title>CartPole Live</title>
        <style>
          body { font-family: Arial, sans-serif; padding: 20px; }
          .row { display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }
          img { border: 1px solid #ddd; border-radius: 10px; }
          input, select, button { padding: 8px; font-size: 14px; }
        </style>
      </head>
      <body>
        <h2>CartPole (Live in Browser)</h2>

        <div class="row">
          <label>Algo:</label>
          <select id="algo">
            <option value="double_dqn" selected>double_dqn</option>
            <option value="dqn">dqn</option>
          </select>

          <label>FPS:</label>
          <input id="fps" type="number" value="30" min="1" max="60" />

          <label>Max steps:</label>
          <input id="steps" type="number" value="500" min="1" max="5000" />

          <button onclick="start()">Start</button>
          <button onclick="stop()">Stop</button>
        </div>

        <p id="status"></p>

        <img id="feed" width="640" />

        <script>
          function start() {
            const algo = document.getElementById("algo").value;
            const fps = document.getElementById("fps").value;
            const steps = document.getElementById("steps").value;
            const url = `/play/stream?algo=${encodeURIComponent(algo)}&fps=${fps}&max_steps=${steps}&t=${Date.now()}`;

            document.getElementById("feed").src = url;
            document.getElementById("status").innerText = "Streaming...";
          }

          function stop() {
            document.getElementById("feed").src = "";
            document.getElementById("status").innerText = "Stopped.";
          }
        </script>
      </body>
    </html>
    """


@app.get("/play/stream")
def play_stream(
    algo: str = Query("double_dqn"),
    env_id: str = Query("CartPole-v1"),
    seed: Optional[int] = Query(None),
    fps: int = Query(30, ge=1, le=60),
    max_steps: int = Query(500, ge=1, le=5000),
):
    frame_delay = 1.0 / float(fps)

    def gen():
        boundary = b"--frame\r\n"
        for frame_rgb, step_idx, total_reward, meta in iter_episode_frames(
            algo=algo, env_id=env_id, seed=seed, max_steps=max_steps
        ):
            img = Image.fromarray(frame_rgb)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            jpg = buf.getvalue()

            yield boundary
            yield b"Content-Type: image/jpeg\r\n"
            yield f"X-Step: {step_idx}\r\nX-Reward: {total_reward}\r\n".encode()
            yield b"\r\n"
            yield jpg
            yield b"\r\n"

            time.sleep(frame_delay)

    return StreamingResponse(
        gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )
