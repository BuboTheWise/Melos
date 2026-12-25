# Profiles

The **Starter Style Library** lives in [`../src/melos/data/styles/`](../src/melos/data/styles/) so it is packaged with `pip install melos`. It holds 12 curated, song-agnostic `melos-sonic-profile/1` styles described purely by musical and acoustic traits.

List them:

```bash
melos profile list
melos profile list --tag cyberpunk --json
```

Batch-test lyrics across them:

```bash
melos style-sweep --lyrics lyrics.txt --profiles all --dry-run --json
```

Add your own styles by putting extra `melos-sonic-profile/1` JSON files in a directory and passing `--dir <dir>` to `melos profile list` or `--styles-dir <dir>` to `melos style-sweep`. A custom style with the same `id` replaces the built-in one. Keep captions positive-only and leave `vocal_profile` as `"any"` unless the style is instrumental.
