$ErrorActionPreference = 'Continue'  # MiKTeX ghi canh bao ra stderr; loi that duoc bat qua LASTEXITCODE
Push-Location -LiteralPath $PSScriptRoot
try {
    New-Item -ItemType Directory -Force -Path 'build' | Out-Null
    for ($pass = 1; $pass -le 3; $pass++) {
        & xelatex --disable-installer -no-shell-escape -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
        if ($LASTEXITCODE -ne 0) { throw "XeLaTeX failed. See build/main.log." }
    }
} finally {
    Pop-Location
}
