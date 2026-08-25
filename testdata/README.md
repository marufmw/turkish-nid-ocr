# testdata

`synthetic/` — generated MRZ strips and fixtures with made-up field values.
Safe to commit; nothing here is a real document.

Real ID photos and their hand-entered ground truth are never committed to
this repo (see `.gitignore`). They are expected to live locally at:

- `testdata/corpus/` — real sample images, gitignored
- `testdata/groundtruth/` — hand-entered field values keyed by filename, gitignored

`cmd/mrzbench` writes scored output (which includes real field values when
`--unsafe-print-pii` is set) to `out/`, also gitignored.
