# Video World Model

Proof-of-concept video world model for temporal analysis without LLM conversion.

## Architecture

1. **State Encoder**: Video frames → State embeddings (CLIP ViT-B/32)
2. **State Tracker**: Learn state transitions (LSTM)
3. **Query Engine**: Find moments by state similarity

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Command Line

```bash
python world_model.py
```

### Web Interface

```bash
python app.py
```

Then open http://localhost:5000

Upload a video and:
- Find specific moments with text queries
- Detect major state transitions
- Predict future states
- Analyze state trajectories

## Features

- Extract states at 1 FPS
- Train transition model
- Detect scene changes
- Answer 4 query types:
  1. Find moment by description
  2. Get major transitions
  3. Predict future states
  4. Get state trajectory in time range

## Performance

- Processes 10-min video in ~2 minutes
- Detects obvious transitions (scene changes)
- Query similarity >0.5 for relevant moments
