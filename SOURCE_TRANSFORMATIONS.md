# Mechanical source transformations for double-blind review

The research logic is preserved. Packaging performs only:

1. replacement of machine-specific repository roots by paths relative
   to the extracted package;
2. replacement of external EEG raw-data roots by a generic
   `~/routecert_data/` location;
3. movement of historical implementation files from `scripts/` to
   `implementation/`;
4. removal of exporter, synchronization, and paper-freeze utilities
   that are unrelated to scientific reproduction;
5. addition of the stable `reproduce.py` reviewer interface.
6. addition of clean claim-oriented wrappers under `experiments/`.

Historical numeric filenames remain inside `implementation/` solely to
preserve traceability to frozen evidence. Reviewers need not invoke
them directly.
