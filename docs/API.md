# API and storage

FastAPI provides interactive OpenAPI documentation at `http://127.0.0.1:8000/docs` and the machine-readable schema at `/openapi.json`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Model readiness |
| GET | `/api/model` | Metrics and reference sensor bands |
| GET | `/api/assets` | Fleet register with latest readings |
| GET | `/api/overview` | Fleet aggregates |
| GET | `/api/assets/{asset_id}/history?limit=60` | Recent observations |
| POST | `/api/predict` | Hypothetical risk and explanation (not stored) |
| POST | `/api/readings` | Record manual sensor reading |
| POST | `/api/simulate?scenario=stress` | Generate one sample per asset |
| GET | `/api/alerts` | Recent alert inbox |
| POST | `/api/alerts/{alert_id}/ack` | Acknowledge alert |
| GET / POST | `/api/work-orders` | List or create maintenance tasks |
| POST | `/api/work-orders/{order_id}/close` | Close task |
| POST | `/api/import` | Validated CSV import |
| GET | `/api/export` | Up to 10,000 recent readings in CSV |

Example POST `/api/predict` JSON:

```json
{"temperature":85,"vibration":6,"pressure":6.2,"rpm":2000,"current":27,"age_hours":5000,"load":78}
```

For `/api/readings`, include an `asset_id` such as `AP-001`. For CSV import, the JSON body has a `csv` string containing the header and rows. CSV columns are exactly the seven sensor features plus `asset_id`. Rows must refer to existing assets. Invalid rows reject the entire import. Alerts are deduplicated while an alert of the same severity remains unacknowledged for that asset. Acknowledgment is a review action, not a risk resolution. Work orders are independent local task records.

SQLite holds four tables: assets, readings, alerts and work_orders. Readings include source (`simulated`, `manual` or `csv`), server timestamp in UTC, feature values, risk score, status and anomaly flag. Imported timestamps are not supported in this version. Readings are ordered by insertion ID. The database is initialized on first startup and persisted in `data/assetpulse.db`.

The service binds to localhost, checks allowed hosts and rejects foreign-origin browser mutations. It does not implement authentication or authorization and is intended only for a trusted local single-user workspace. Do not expose the service to a LAN or public internet without access controls and deployment hardening.
