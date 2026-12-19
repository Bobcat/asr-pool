# ASR data retention

ASR Pool needs audio until the last reader finishes. Clients need the result for
longer, especially when they reconnect or download subtitles. This design covers
the pool and worker. It does not establish a private mode or a zero-retention
guarantee for any client.

## Ownership and lifetime

| Data | Owner | Deletion point |
| --- | --- | --- |
| Multipart body | Pool HTTP handler | Release references after the request |
| Uploaded audio | Pool | On queued cancellation or when processing ends, including failure |
| Progress and runner scratch files | Pool | With the job workspace, immediately on failure or cancellation once readers stop |
| Successful SRT | Pool | When the completed record expires or is evicted |
| Response, inline SRT, errors and completion events | Pool | On record eviction, shutdown or restart. The event count cap can evict events earlier |
| Staged SRT download | Worker | On publication, failure or recovery of an interrupted download |
| Original audio, playable snippet, delivered SRT and job status | Calling application | According to that application's policy |

### Admission and cleanup

Validate the request and compare the normalized fields and audio digest before
writing a file. Identical retries return the existing state. A changed payload
under the same ID returns 409. A full queue returns 429 without creating a job.

Use a private, local `.asr-jobs-v1` directory under the configured work root.
One pool holds an exclusive directory lock. Each accepted request gets a fresh
random directory independent of the client ID. A second pool must refuse to
start on the same spool. Keep the input through alignment, diarization and
subtitle generation. A timeout ends the client wait but cannot stop a blocking
reader. Keep its slot and files until that call returns. Retry failed deletions
on the cleanup timer. A persistent storage error needs operator intervention.

On shutdown, stop admission and signal the runner threads to stop their own
child processes. Release queued inputs and retained results before waiting
for active readers. Hold the spool lock until they finish. On startup, remove
the previous process's job directories from this spool. Records and cursors
are volatile. Leave legacy uploads, old result directories and unrelated
files alone. Historical cleanup requires a separate inventory and approval.

### Results and delivery

The checked-in settings allow 12 interactive and 70 normal queued requests,
six runner slots, 10,000 records and 20,000 completion events. The record
limit evicts the oldest terminal records first. Active jobs stay in the queue
or on their runner. The retention clock starts when a request finishes.

| State | Record retention | Pool files |
| --- | --- | --- |
| Completed | 900 seconds | SRT and job scratch data for the same window |
| Failed | 1,800 seconds | Remove after the reader exits |
| Cancelled | 600 seconds | Remove after the reader exits |

Sweep every 30 seconds even when idle. Expiry can lag by one sweep under normal
operation. Eviction must also remove replayable response data. Keep sequence
numbers monotonic across gaps. A new process starts a new feed. Once a record
expires, reject new downloads. Active downloads keep their workspace until
the last response finishes or disconnects. Shutdown keeps the spool lock
during this cleanup.

- Omni Translate and OmniChat live consume JSON text or segments.
- OmniScripta live consumes inline `result.srt_text` from the completion stream.
- OmniScripta uploads and OmniChat audio jobs need a downloadable SRT. The
  worker submits a stable request ID, receives completions over SSE and checks
  outstanding IDs through consumer-scoped status polling. A missed event can
  be recovered while the record exists. Do not copy transcript text into
  status polling. A transport outage leaves the job pending. A confirmed
  missing result must lead to an explicit error. Never report success with
  a missing requested artifact.
- On worker restart, requeue interrupted jobs with the same ID. The pool can
  deduplicate only while it retains the record. A retry after expiry or a
  pool restart can run transcription again.

## Limits and rollout

Counts and time limits do not bound bytes. Multipart parsing still buffers the
body. Use a request body limit at ingress and a quota on the local spool.
Set byte budgets only after measuring supported upload sizes, concurrency and
SRT sizes. Monitor free space and cleanup warnings. Treat logs, crash dumps,
swap, backups, client storage and worker queues as separate retention surfaces.
Unlinking a file does not erase every physical copy.

Review and roll out input cleanup first, then idle result eviction and status
recovery, then worker handoff. Before enabling private speech, verify all three
against synthetic jobs in a development environment. Check identical retries,
queue rejection, timeout with an active reader, cancellation, disk errors,
restart with stale files, idle expiry, overflow, consumer isolation, missed and
duplicate events, stream resets and interrupted SRT downloads. Exercise live
inline subtitles, text-only output, file downloads, snippet playback and
downstream subtitle processing. Review logging and byte limits separately.
