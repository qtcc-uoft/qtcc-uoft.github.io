# qtcc-uoft.github.io

Source for my personal website, <https://qtcc-uoft.github.io>. Pushing to `main` deploys it automatically via GitHub Actions ([.github/workflows/deploy.yml](.github/workflows/deploy.yml)).

## Local preview

Run the site at <http://localhost:4000> to check changes before pushing. Works offline once set up.

**One-time setup** (Windows, PowerShell):

```powershell
winget install RubyInstallerTeam.RubyWithDevKit.3.3   # installs to C:\Ruby33-x64
# open a new terminal, then in this folder:
ridk install 3          # MSYS2 toolchain for building native gems
bundle install
```

**Each time:**

```
serve
```

(or double-click `serve.cmd`). This works in cmd, PowerShell (`.\serve`) and Git Bash (`./serve.cmd`).

Open <http://localhost:4000>. Pages rebuild and the browser reloads automatically when you save a file (takes ~15 s); edits to `_config.yml` need a restart (Ctrl+C, then run it again). Pass extra Jekyll flags through, e.g. `serve --port 4001`.

Local-only settings live in [\_config.dev.yml](_config.dev.yml), layered on top of `_config.yml`. It disables ImageMagick's responsive-image generation, so images are served at full size locally; the live site still generates them.

## Where things live

| What                    | File(s)                                       |
| ----------------------- | --------------------------------------------- |
| Site-wide settings      | [\_config.yml](_config.yml)                   |
| Pages (about, CV, etc.) | [\_pages/](_pages/)                           |
| Publications            | [\_bibliography/papers.bib](_bibliography/papers.bib), PDFs in [assets/pdf/](assets/pdf/) |
| CV content              | [assets/json/resume.json](assets/json/resume.json) or [\_data/cv.yml](_data/cv.yml) (fallback) |
| Blog posts              | [\_posts/](_posts/)                           |
| Projects                | [\_projects/](_projects/)                     |
| Theme colours           | [\_sass/\_themes.scss](_sass/_themes.scss), [\_sass/\_variables.scss](_sass/_variables.scss) |

Publication entries support extra BibTeX fields such as `pdf`, `code`, `slides`, `poster`, `video`, `website`, `arxiv`, `abstract` and `bibtex_show`.

The template's own docs cover everything else: [INSTALL.md](INSTALL.md), [CUSTOMIZE.md](CUSTOMIZE.md), [FAQ.md](FAQ.md).

## Credits

Built on [al-folio](https://github.com/alshedivat/al-folio), a Jekyll theme for academics by Maruan Al-Shedivat and contributors, released under the [MIT License](LICENSE). al-folio was originally based on the [\*folio theme](https://github.com/bogoli/-folio) by [Lia Bogoev](https://liabogoev.com).
