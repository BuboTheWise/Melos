# AGENTS.md

Guidelines for autonomous development agents working in `BuboTheWise/Melos`.

## Mitos

Generic TUI behaviour belongs in [Mitos](https://github.com/BuboTheWise/Mitos). Change Mitos first, then bump the `mitos` pin. Melos supplies only its steps, decision table, remedies, and parsers through `MelosGuide(MitosApp)`.

## Scope

- Melos is currently a **spec and requirements stub**. Read [docs/SPEC.md](docs/SPEC.md) and [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) before changing anything.
- Do not migrate or add tools until the OPSEC audit of the existing tooling is complete and the migration is requested.
- Follow the Aedifico development process for this repository. Do not add approval gates to agent instructions; a request to do the work is the approval.

## Authorship

- Commit and push as `BuboTheWise <bubo.the.wise@gmail.com>`, both author and committer.
- Keep `main` as the default branch.

## OPSEC

Before every commit, check every changed file and the commit message for:

- personal names and local usernames;
- real home paths (write `/home/<user>` instead);
- private hostnames, LAN or tailnet addresses, and personal email addresses;
- private repository names and private project details.

Use generic worker labels (for example `gpu-worker-1`) in examples. The local worker roster `~/.hermes/melos-workers.json` names hosts and must never be committed.

## Song-agnostic tooling

- Melos is the general engine, QA gate, provenance layer, and Hermes plugin. Song projects are separate data repositories that hold `job.json` files, lyrics, profiles, and renders.
- Never hardcode a song title, artist or persona, genre, key, tempo, or vocal constraint in Melos code, defaults, docs, or the plugin. Vocal constraints are per-project configuration (`job.json` or the project profile, `qa.vocal_profile`).
- Do not commit copyrighted third-party audio or model weights.

## Hermes

- Custom Hermes plugins and skills live in plugin or profile folders (for example `~/.hermes/plugins/` and `~/.hermes/skills/`). Never modify the Hermes Agent source checkout (`~/.hermes/hermes-agent`).

## Licensing

- Keep the core MIT licensed and free of Meta and Google model dependencies.
- If code is ever adapted from another project, keep its license text and notices and record it in a notices file.
