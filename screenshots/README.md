# SynView screenshot review

Captured from the native Rune UI using its headless GPU renderer at 1560 × 980. These are actual application frames generated from the current source, not mockups.

| File | Screen | What to review |
|---|---|---|
| `01-overview.png` | Overview | Workspace metrics, navigation and recent datasets |
| `02-datasets.png` | Datasets | Dataset list, paginated sample browser, preview and annotation legend |
| `03-models.png` | Models | SegTest YAML selection and run actions |
| `04-experiments.png` | Experiments | Job status, refresh/cancel actions and log panel |
| `05-compare.png` | Compare | Dataset/dataset, model/dataset and model/model workflows |
| `06-reports.png` | Reports | Report discovery and evaluation report area |

To recapture one screen after a UI change:

```bash
SYNVIEW_CAPTURE_PAGE=compare cargo test capture_review_screenshots -- --nocapture
```

Valid page values: `overview`, `datasets`, `models`, `experiments`, `compare`, `reports`.
