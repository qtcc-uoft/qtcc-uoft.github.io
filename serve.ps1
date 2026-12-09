# Preview the site locally at http://localhost:4000 with live reload.
# Usage:  .\serve.ps1        (Ctrl+C to stop)

$ruby = "C:\Ruby33-x64\bin"
if ((Test-Path $ruby) -and -not ($env:PATH -split ';' -contains $ruby)) {
    $env:PATH = "$ruby;$env:PATH"
}

Set-Location $PSScriptRoot
bundle exec jekyll serve --config _config.yml,_config.dev.yml --livereload --force_polling @args
