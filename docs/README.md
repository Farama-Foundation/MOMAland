# MOMAland documentation

This folder contains the documentation for MOMAland.

For more information about how to contribute to the documentation go to our [CONTRIBUTING.md](https://github.com/Farama-Foundation/Celshast/blob/main/CONTRIBUTING.md)

## Build the Documentation

Install the required packages and MOMAland (or your fork):

```
pip install -r docs/requirements.txt
pip install -e .
```

To build the documentation once:

```
cd docs
make dirhtml
```

To rebuild the documentation automatically every time a change is made:

```
cd docs
sphinx-autobuild -b dirhtml . _build
```

## Environment GIFs

Run these commands from the repository root. MO-Beach uses a seeded rollout. MO-RouteChoice shows successive one-step episodes as more drivers take the cross-link in the Braess network and then switch back.

```bash
python -m momaland.utils.generate_gif_image mobeach_v0 --output docs/_static/gifs/mobeach.gif
python -m momaland.utils.generate_gif_image moroute_choice_v0 --output docs/_static/gifs/moroute_choice.gif
```

## Agent and LLM support

The website is also published for LLMs and agents: `docs/_extra/llms.txt` (an index of the documentation, update it when adding or renaming pages) and `docs/_extra/robots.txt` are copied to the site root, `sphinx-sitemap` generates `sitemap.xml`, and the docs workflows build a markdown copy of every page (e.g., `api/aec/` → `api/aec.md`) with:

```
sphinx-build -b markdown -d _build/.doctrees docs _build_md
rsync -a --include='*/' --include='*.md' --exclude='*' --prune-empty-dirs _build_md/ _build/
```
