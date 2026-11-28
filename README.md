# IdeaforgeHP

Development repo for the ideaForge UAV Visual Geo-Localisation Challenge
(end-term, team 5624). The submission containers and the final folder layout
are assembled from this repo later; see `.claude/CLAUDE.md` for the end-term
requirements, scoring and rules, and the branch workflow.

- `jetson` (default): Jetson container development and shared pipeline code.
- `gpu`: branched from `jetson`; holds the GPU container work.

Both branches change only through pull requests. Checks:

```
python3 -m unittest discover tests
python3 scripts/check_guidelines.py
```
