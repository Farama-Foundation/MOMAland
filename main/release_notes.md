# Release Notes

## v0.3.0

*Released on 2026-11-03 - [GitHub](https://github.com/Farama-Foundation/MOMAland/releases/tag/v0.3.0) - [PyPI](https://pypi.org/project/momaland/0.3.0/)*

### Python 3.11–3.13 support

#### Breaking changes

* Dropped Python 3.9 (#68) and 3.10 (#104); MOMAland now requires Python >=3.11
* Require NumPy >=2.0 (#88); dependency minimums raised (see below)

#### New features

* Python 3.13 support (#88)
* Switched from pygame to the maintained pygame-ce fork (#81)

#### Bug fixes

* Parallel `step` now returns terminations before truncations in gem_mining, item_gathering and route_choice (#107)

#### Maintenance

* Dependency minimums raised so every declared floor is installable on Python 3.11–3.13: `pettingzoo>=1.24.4`, `numpy>=2.1`, `pygame-ce>=2.5.1`, `pillow>=10.4` (#109)
* Declared the `PyOpenGL` dependency used by CrazyRL rendering (#109)
* `wandb` moved to the `learning` extra (#87)
* Lighter pygame init in connect4, item_gathering and crazyrl (#83)
* Route-choice networks load with an explicit `links` edge key (#81)
* CI: pre-commit runs on Python 3.11 (#108), updated GitHub Actions

#### Docs

* Alphabetized the all-environments table (#91)
* Docs versioning fixes (#92), theme update (#93), reference info (#94)

---

#### What’s Changed

* Bump libraries used in the project, remove python 3.9 by @ffelten in [https://github.com/Farama-Foundation/MOMAland/pull/68](https://github.com/Farama-Foundation/MOMAland/pull/68)
* Use lightweight pygame init in connect4, item_gathering, crazyrl by @RewardGuard in [https://github.com/Farama-Foundation/MOMAland/pull/83](https://github.com/Farama-Foundation/MOMAland/pull/83)
* Upgrade to pygame-ce, fix CI by @bgreg in [https://github.com/Farama-Foundation/MOMAland/pull/81](https://github.com/Farama-Foundation/MOMAland/pull/81)
* Move WandB to learning not general dependency by @jkterry1 in [https://github.com/Farama-Foundation/MOMAland/pull/87](https://github.com/Farama-Foundation/MOMAland/pull/87)
* Bump pytest by @jkterry1 in [https://github.com/Farama-Foundation/MOMAland/pull/90](https://github.com/Farama-Foundation/MOMAland/pull/90)
* Update to Numpy 2.0 and Python 3.13 by @bgreg in [https://github.com/Farama-Foundation/MOMAland/pull/88](https://github.com/Farama-Foundation/MOMAland/pull/88)
* Alphabetize the all-environments table to match the sidebar by @RewardGuard in [https://github.com/Farama-Foundation/MOMAland/pull/91](https://github.com/Farama-Foundation/MOMAland/pull/91)
* Deploy main-branch docs under /main/ so the version selector loads by @BolunDai0216 in [https://github.com/Farama-Foundation/MOMAland/pull/92](https://github.com/Farama-Foundation/MOMAland/pull/92)
* chore(docs): update to use celshast by @Trenza1ore in [https://github.com/Farama-Foundation/MOMAland/pull/93](https://github.com/Farama-Foundation/MOMAland/pull/93)
* Removing opengl dependencies by @jkterry1 in [https://github.com/Farama-Foundation/MOMAland/pull/89](https://github.com/Farama-Foundation/MOMAland/pull/89)
* Update maintenance and reference info by @rradules in [https://github.com/Farama-Foundation/MOMAland/pull/94](https://github.com/Farama-Foundation/MOMAland/pull/94)
* Potential fix for code scanning alert no. 3: Workflow does not contain permissions by @jkterry1 in [https://github.com/Farama-Foundation/MOMAland/pull/95](https://github.com/Farama-Foundation/MOMAland/pull/95)
* Potential fix for code scanning alert no. 2: Workflow does not contain permissions by @jkterry1 in [https://github.com/Farama-Foundation/MOMAland/pull/96](https://github.com/Farama-Foundation/MOMAland/pull/96)
* Potential fix for code scanning alert no. 1: Workflow does not contain permissions by @jkterry1 in [https://github.com/Farama-Foundation/MOMAland/pull/97](https://github.com/Farama-Foundation/MOMAland/pull/97)
* Bump actions/download-artifact from 4 to 8 by @dependabot[bot] in [https://github.com/Farama-Foundation/MOMAland/pull/98](https://github.com/Farama-Foundation/MOMAland/pull/98)
* Bump actions/checkout from 2 to 7 by @dependabot[bot] in [https://github.com/Farama-Foundation/MOMAland/pull/99](https://github.com/Farama-Foundation/MOMAland/pull/99)
* Bump actions/upload-artifact from 4 to 7 by @dependabot[bot] in [https://github.com/Farama-Foundation/MOMAland/pull/100](https://github.com/Farama-Foundation/MOMAland/pull/100)
* Bump actions/setup-python from 2 to 7 by @dependabot[bot] in [https://github.com/Farama-Foundation/MOMAland/pull/101](https://github.com/Farama-Foundation/MOMAland/pull/101)
* Drop Python 3.10 support by @jyotirmaypaliwal in [https://github.com/Farama-Foundation/MOMAland/pull/104](https://github.com/Farama-Foundation/MOMAland/pull/104)
* ci: run pre-commit on Python 3.11 by @hiazmani in [https://github.com/Farama-Foundation/MOMAland/pull/108](https://github.com/Farama-Foundation/MOMAland/pull/108)
* Return terminations before truncations from parallel step by @salma2vec in [https://github.com/Farama-Foundation/MOMAland/pull/107](https://github.com/Farama-Foundation/MOMAland/pull/107)

#### New Contributors

* @RewardGuard made their first contribution in [https://github.com/Farama-Foundation/MOMAland/pull/83](https://github.com/Farama-Foundation/MOMAland/pull/83)
* @bgreg made their first contribution in [https://github.com/Farama-Foundation/MOMAland/pull/81](https://github.com/Farama-Foundation/MOMAland/pull/81)
* @jkterry1 made their first contribution in [https://github.com/Farama-Foundation/MOMAland/pull/87](https://github.com/Farama-Foundation/MOMAland/pull/87)
* @BolunDai0216 made their first contribution in [https://github.com/Farama-Foundation/MOMAland/pull/92](https://github.com/Farama-Foundation/MOMAland/pull/92)
* @Trenza1ore made their first contribution in [https://github.com/Farama-Foundation/MOMAland/pull/93](https://github.com/Farama-Foundation/MOMAland/pull/93)
* @dependabot[bot] made their first contribution in [https://github.com/Farama-Foundation/MOMAland/pull/98](https://github.com/Farama-Foundation/MOMAland/pull/98)
* @jyotirmaypaliwal made their first contribution in [https://github.com/Farama-Foundation/MOMAland/pull/104](https://github.com/Farama-Foundation/MOMAland/pull/104)
* @salma2vec made their first contribution in [https://github.com/Farama-Foundation/MOMAland/pull/107](https://github.com/Farama-Foundation/MOMAland/pull/107)

**Full Changelog**: [https://github.com/Farama-Foundation/MOMAland/compare/v0.2.0…v0.3.0](https://github.com/Farama-Foundation/MOMAland/compare/v0.2.0...v0.3.0)

## v0.2.0

*Released on 2025-10-07 - [GitHub](https://github.com/Farama-Foundation/MOMAland/releases/tag/v0.2.0) - [PyPI](https://pypi.org/project/momaland/0.2.0/)*

### Reviews, Updates, and Maintenance

This one has been on our TODO for a while.
Updating the library to newer versions of Python, general maintenance, a few fixes and improvements found when dealing with the reviewers’ comments.

Thanks to all contributors!

#### New features

* ItemGathering now supports stochasticity by @rradules in [https://github.com/Farama-Foundation/momaland/pull/69](https://github.com/Farama-Foundation/momaland/pull/69)
* Continuous centralization wrapper by @rradules in [https://github.com/Farama-Foundation/momaland/pull/70](https://github.com/Farama-Foundation/momaland/pull/70)

#### Bug Fixes

* Missing arg in log_all_multi_policy_metrics by @AdrienBolling in [https://github.com/Farama-Foundation/momaland/pull/59](https://github.com/Farama-Foundation/momaland/pull/59)

#### Maintenance

* Update actions and pre-commit by @ffelten in [https://github.com/Farama-Foundation/momaland/pull/62](https://github.com/Farama-Foundation/momaland/pull/62)
* Add Python 3.12 support by @ffelten in [https://github.com/Farama-Foundation/momaland/pull/63](https://github.com/Farama-Foundation/momaland/pull/63)
* Bump pre-commit, PettingZoo, Gymnasium, remove Python 3.8 by @ffelten in [https://github.com/Farama-Foundation/momaland/pull/67](https://github.com/Farama-Foundation/momaland/pull/67)

#### Typos

* Fix links on “All Environments” docs page by @timondesch in [https://github.com/Farama-Foundation/momaland/pull/61](https://github.com/Farama-Foundation/momaland/pull/61)
* Fix typo #64 by @KevayneCst in [https://github.com/Farama-Foundation/momaland/pull/65](https://github.com/Farama-Foundation/momaland/pull/65)

#### New Contributors

* @AdrienBolling made their first contribution in [https://github.com/Farama-Foundation/momaland/pull/59](https://github.com/Farama-Foundation/momaland/pull/59)
* @timondesch made their first contribution in [https://github.com/Farama-Foundation/momaland/pull/61](https://github.com/Farama-Foundation/momaland/pull/61)
* @KevayneCst made their first contribution in [https://github.com/Farama-Foundation/momaland/pull/65](https://github.com/Farama-Foundation/momaland/pull/65)

**Full Changelog**: [https://github.com/Farama-Foundation/momaland/compare/0.1.1…v0.2.0](https://github.com/Farama-Foundation/momaland/compare/0.1.1...v0.2.0)

## 0.1.1

*Released on 2024-06-19 - [GitHub](https://github.com/Farama-Foundation/MOMAland/releases/tag/0.1.1) - [PyPI](https://pypi.org/project/momaland/0.1.1/)*

### Paper version!

This version of the code was used in the paper introducing MOMAland.

#### What’s Changed

* Evaluation route choice + renaming references of “congestion” game to route_choice for consistency by @hiazmani in [https://github.com/Farama-Foundation/momaland/pull/58](https://github.com/Farama-Foundation/momaland/pull/58)
* Extend IG with reward modes, make terms uniform across IG and BPD by @rradules in [https://github.com/Farama-Foundation/momaland/pull/57](https://github.com/Farama-Foundation/momaland/pull/57)

**Full Changelog**: [https://github.com/Farama-Foundation/momaland/compare/0.1.0…0.1.1](https://github.com/Farama-Foundation/momaland/compare/0.1.0...0.1.1)

## 0.1.0

*Released on 2024-05-03 - [GitHub](https://github.com/Farama-Foundation/MOMAland/releases/tag/0.1.0) - [PyPI](https://pypi.org/project/momaland/0.1.0/)*

Intermediary version bringing a lot of new features :)

### What’s Changed

* Absolute gem by @hiazmani in [https://github.com/Farama-Foundation/momaland/pull/24](https://github.com/Farama-Foundation/momaland/pull/24)
* MOMAPPO Implementation for CrazyRL by @umutucak in [https://github.com/Farama-Foundation/momaland/pull/20](https://github.com/Farama-Foundation/momaland/pull/20)
* Feature/momappo discrete by @ffelten in [https://github.com/Farama-Foundation/momaland/pull/26](https://github.com/Farama-Foundation/momaland/pull/26)
* Add Wandb logging to MOMAPPOs by @ffelten in [https://github.com/Farama-Foundation/momaland/pull/27](https://github.com/Farama-Foundation/momaland/pull/27)
* Connect 4 Visualization for Dynamic Board Sizes by @umutucak in [https://github.com/Farama-Foundation/momaland/pull/25](https://github.com/Farama-Foundation/momaland/pull/25)
* Outer Loop OLS for MOMAPPO by @umutucak in [https://github.com/Farama-Foundation/momaland/pull/28](https://github.com/Farama-Foundation/momaland/pull/28)
* MO Connect 4, Breakthrough and Samegame by @rradules in [https://github.com/Farama-Foundation/momaland/pull/21](https://github.com/Farama-Foundation/momaland/pull/21)
* Merge Mo-Games into main by @hiazmani in [https://github.com/Farama-Foundation/momaland/pull/35](https://github.com/Farama-Foundation/momaland/pull/35)
* MO Ingenious by @rradules in [https://github.com/Farama-Foundation/momaland/pull/29](https://github.com/Farama-Foundation/momaland/pull/29)
* Doc/webpage by @umutucak in [https://github.com/Farama-Foundation/momaland/pull/31](https://github.com/Farama-Foundation/momaland/pull/31)
* RecordStatisticsWrapper for AEC by @umutucak in [https://github.com/Farama-Foundation/momaland/pull/38](https://github.com/Farama-Foundation/momaland/pull/38)
* Notebook for Demonstration by @umutucak in [https://github.com/Farama-Foundation/momaland/pull/39](https://github.com/Farama-Foundation/momaland/pull/39)
* MO-Multiwalker-Stability Environment by @umutucak in [https://github.com/Farama-Foundation/momaland/pull/41](https://github.com/Farama-Foundation/momaland/pull/41)
* Add docs versioning and add missing requirements by @mgoulao in [https://github.com/Farama-Foundation/momaland/pull/40](https://github.com/Farama-Foundation/momaland/pull/40)
* Experimental launch script by @ffelten in [https://github.com/Farama-Foundation/momaland/pull/42](https://github.com/Farama-Foundation/momaland/pull/42)
* Add stuffs to docs by @ffelten in [https://github.com/Farama-Foundation/momaland/pull/43](https://github.com/Farama-Foundation/momaland/pull/43)
* Add penalty to both rewards by @ffelten in [https://github.com/Farama-Foundation/momaland/pull/45](https://github.com/Farama-Foundation/momaland/pull/45)
* Seed better, fix evaluation by @ffelten in [https://github.com/Farama-Foundation/momaland/pull/46](https://github.com/Farama-Foundation/momaland/pull/46)
* Feature/add uniform weights generation to MOMAPPO by @ffelten in [https://github.com/Farama-Foundation/momaland/pull/48](https://github.com/Farama-Foundation/momaland/pull/48)
* Single Agent wrappers  by @rradules in [https://github.com/Farama-Foundation/momaland/pull/49](https://github.com/Farama-Foundation/momaland/pull/49)
* Independent Q-learning for BPD and Congestion Game by @hiazmani in [https://github.com/Farama-Foundation/momaland/pull/51](https://github.com/Farama-Foundation/momaland/pull/51)
* Markdown Documentation for Undocumented Environments by @umutucak in [https://github.com/Farama-Foundation/momaland/pull/37](https://github.com/Farama-Foundation/momaland/pull/37)
* Ingenious update by @threepwoody in [https://github.com/Farama-Foundation/momaland/pull/52](https://github.com/Farama-Foundation/momaland/pull/52)
* Evaluation item gathering by @rradules in [https://github.com/Farama-Foundation/momaland/pull/54](https://github.com/Farama-Foundation/momaland/pull/54)
* EzPickle for Environments by @umutucak in [https://github.com/Farama-Foundation/momaland/pull/44](https://github.com/Farama-Foundation/momaland/pull/44)
* remove momultiwalker by @umutucak in [https://github.com/Farama-Foundation/momaland/pull/53](https://github.com/Farama-Foundation/momaland/pull/53)

### New Contributors

* @mgoulao made their first contribution in [https://github.com/Farama-Foundation/momaland/pull/40](https://github.com/Farama-Foundation/momaland/pull/40)
* @threepwoody made their first contribution in [https://github.com/Farama-Foundation/momaland/pull/52](https://github.com/Farama-Foundation/momaland/pull/52)

**Full Changelog**: [https://github.com/Farama-Foundation/momaland/compare/v0.0.2…0.1.0](https://github.com/Farama-Foundation/momaland/compare/v0.0.2...0.1.0)

## 0.0.2: Dummy release 2

*Released on 2023-12-20 - [GitHub](https://github.com/Farama-Foundation/MOMAland/releases/tag/v0.0.2) - [PyPI](https://pypi.org/project/momaland/0.0.2/)*

Bump version to check Pypi

## 0.0.1: Dummy release

*Released on 2023-12-20 - [GitHub](https://github.com/Farama-Foundation/MOMAland/releases/tag/v0.0.1) - [PyPI](https://pypi.org/project/momaland/0.0.1/)*

Trying Pypi workflow.
