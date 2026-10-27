# Multimodal Deepfake Detection (respsync)

Multimodal deepfake detection leveraging audio-visual physiological consistency across breathing and facial signals.

## Setup

```bash
pip install -e ".[dev]"
pytest
```

## Repository Structure

```
xmodal-deepfake/
├── README.md               # Project overview and setup
├── pyproject.toml          # Build configuration and dependencies
├── .gitignore              # Ignored files and patterns
├── .env.example            # Environment variables template
├── config.yaml             # Default configuration and path mappings
├── src/respsync/           # Core library: schema, config, manifest & signal I/O
├── notebooks/              # Exploration and prototyping notebooks (.gitkeep)
├── data/                   # Datasets, manifests, and extracted signals (.gitkeep)
├── outputs/                # Experiment runs, figures, and tables (.gitkeep)
├── docs/                   # AI usage log and architecture decisions
└── tests/                  # Unit tests for schema and I/O
```

Add a folder or module only when real code for it is being written.

## Team Rules

- Branch naming: `<initials>/<topic>`
- Commit message: `<area>: <summary>`
- Never commit data, model weights, or `.env`
- Clear notebook outputs before committing
