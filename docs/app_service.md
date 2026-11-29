# `AppService`: contract between backend, UI and tests (issue #66)

Source of truth: `src/lab03/app/service.py` (types, errors, behaviour rules in the module docstring). The deterministic **fake** is `src/lab03/app/fake.py` (`FakeAppService`, `is_fake = True`). Its numbers are scripted, not experimental results, and must not appear in a report table or figure. The real backend (#67) implements the same `AppService` protocol; the UI (#68) talks only to this interface. `contracts.py` is unchanged.

Labels: `CLEAN`, `WARNING`, `SEEDING`. Risk = P(WARNING) + P(SEEDING). Default update threshold: 128 pending labels. Test labels are never read.

| Call | Does | Returns |
|---|---|---|
| `score(posts)` | scores posts with the served version and puts new ones in the queue | `list[ScoredPost]` in input order |
| `queue(limit=None)` | unlabelled posts, highest risk first (ties by `post_id`) | `list[ScoredPost]` |
| `label(post_id, label)` | confirms or corrects a label; the post leaves the queue | `LabelReceipt` |
| `maybe_update()` | below the threshold: skipped. Otherwise trains a candidate on the pending labels and applies the dev check | `UpdateResult` |
| `versions()` | every version (v0, accepted, rejected); exactly one is `served` | `list[VersionInfo]` |
| `rollback(version)` | makes an accepted version the served one; history stays | `VersionInfo` |

## Rules for the cases the UI must handle

| Case | Behaviour |
|---|---|
| Same post confirmed twice with the same label | `status = "unchanged"`; `pending` does not change |
| Same post confirmed again with another label | `status = "replaced"`; the last label wins; one label per post, so `pending` counts distinct posts |
| 127 pending labels | `maybe_update()` returns `skipped`; the 128th label makes `ready_for_update` true |
| Candidate fails the dev check (candidate F1 not strictly above the served F1; equal counts as rejected, like S2) | `status = "rejected"`; the served version is unchanged; the candidate is listed with `accepted = false`; the pending labels count as used |
| Rollback | only to an accepted version; the next candidate is compared with the restored version; version numbers keep increasing |
| Same `post_id` with different text in `score` | `DuplicatePostError`, nothing is added |
| Temporary failure of the service | `ServiceUnavailableError`; state unchanged, the call can be repeated |

Error codes (stable strings for the UI): `unknown_post`, `invalid_label`, `duplicate_post`, `unknown_version`, `version_not_restorable`, `service_unavailable`.

## Examples (output of `FakeAppService(threshold=2)`, synthetic posts)

**`score`**

```json
[
  {
    "post_id": "demo-001",
    "text": "Barista needed, 8 hours a day, salary listed, contact the shop manager.",
    "probs": [
      0.452859,
      0.049591,
      0.49755
    ],
    "risk": 0.547141,
    "predicted": "SEEDING",
    "model_version": 0
  }
]
```

**`queue(limit=2)`**

```json
[
  {
    "post_id": "demo-002",
    "text": "Earn 50 million a month from home, no experience, transfer a deposit first.",
    "probs": [
      0.039629,
      0.465126,
      0.495245
    ],
    "risk": 0.960371,
    "predicted": "SEEDING",
    "model_version": 0
  }
]
// ... second item
```

**`label`**

```json
{
  "post_id": "demo-002",
  "label": "SEEDING",
  "status": "added",
  "pending": 1,
  "threshold": 2,
  "ready_for_update": false
}
```

**`maybe_update`**

```json
{
  "status": "accepted",
  "served_version": 1,
  "candidate_version": 1,
  "n_labels_used": 2,
  "f1_dev_candidate": 0.64,
  "f1_dev_served_before": 0.6,
  "train_sec": 0.52,
  "reason": "dev check passed: candidate F1 0.64 > served F1 0.60"
}
```

**`versions`**

```json
[
  {
    "version": 0,
    "accepted": true,
    "served": false,
    "f1_dev": 0.6,
    "train_sec": 0.0,
    "n_labels_used": 0
  },
  {
    "version": 1,
    "accepted": true,
    "served": true,
    "f1_dev": 0.64,
    "train_sec": 0.52,
    "n_labels_used": 2
  }
]
```

**`rollback(0)`**

```json
{
  "version": 0,
  "accepted": true,
  "served": true,
  "f1_dev": 0.6,
  "train_sec": 0.0,
  "n_labels_used": 0
}
```

## Tests

`tests/test_app_service.py` runs on the fake. The backend adds its factory to `FACTORIES` in that file and must pass the same tests (it drops the one assertion on `is_fake`).
