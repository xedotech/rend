# Founder scale directive, 2026-09-27

The founder's instruction in this session, preserved verbatim:

> Let's scale it build for pc,Linux,mac,racks and data centers
> Reconstruct
> Use the best ui/ux
> Create motion introduction video using best Apple style and OpenAI style 3d motion graphics animation video 60secs
> Etc
> Scale
> Perfect
> Test
> Package
> All the apps and softwares etc
> Update the repo when done or when finished a major non issue tweak etc
> Or maybe full rebuild
> Test etc
> Also it's not just for 8-16gb ram laptops

## How it changes scope

1. **All memory sizes.** Rend is not limited to 8–16 GiB laptops. The same hard-ceiling contract applies from an 8 GiB laptop through workstations to rack servers with hundreds of GiB. `rend_core::sysmem::Tier` (edge < 24 GiB ≤ workstation ≤ 192 GiB < server) only picks default ceilings and labels. It is not an eligibility gate. The 8–16 GiB PC remains the first *consumer* acceptance target, because a hard ceiling matters most there.
2. **Platforms: Linux, Windows and macOS.** macOS joins as a build and package target. macOS has no per-process hard memory limit Rend can apply to a launched program, so ceilings there are **measure-only** and must be requested explicitly (`--allow-unenforced`). A macOS run can never show a GREEN kernel-enforced Proof.
3. **Racks and data centers.** `rend serve` turns any host into a node with a hard admission ceiling, an optional kernel ceiling and an OpenAI-compatible API. `rend fleet` routes across nodes, which can be pinned or can join themselves. Fleet capacity is only ever the sum of what live nodes report. This extends stage 12 of the product contract. Multi-host and data-center-scale claims still need multi-host evidence; see [SCALE_OUT.md](SCALE_OUT.md).
4. **Reconstruct, not discard.** A full rebuild was considered and rejected. The existing decoder, tokenizer, budget and Proof work is verified evidence. Deleting it would lose parity and ceiling results that took many experiments to establish. The reconstruction therefore generalises it: cross-platform ceilings, a serving layer, a fleet layer, redesigned UIs and packaging for all three operating systems.
5. **Best UI/UX and a motion introduction.** This covers a redesigned desktop app, a web console for nodes and fleets, and a 60-second intro film. The intro film states only claims that the evidence ledger supports.

The honesty rules in `AGENTS.md` are unchanged. They apply to every new surface: marketing video, fleet dashboards and package names.
