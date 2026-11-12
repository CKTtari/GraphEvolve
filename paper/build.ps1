param(
    [string]$Python = 'E:\.conda\nlphw\python.exe',
    [string]$TexBin = 'E:\texlive\2025\bin\windows'
)
$ErrorActionPreference = 'Stop'
$paperRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $paperRoot
try {
    New-Item -ItemType Directory -Force -Path 'cache/paper_build' | Out-Null
    & $Python 'fig/generate.py'
    if ($LASTEXITCODE -ne 0) { throw 'Figure generation failed.' }
    & "$TexBin/pdflatex.exe" '-interaction=nonstopmode' '-halt-on-error' '-output-directory=cache/paper_build' 'main.tex'
    if ($LASTEXITCODE -ne 0) { throw 'First LaTeX pass failed.' }
    & "$TexBin/bibtex.exe" 'cache/paper_build/main'
    if ($LASTEXITCODE -ne 0) { throw 'Bibliography generation failed.' }
    for ($paperPass = 0; $paperPass -lt 2; $paperPass++) {
        & "$TexBin/pdflatex.exe" '-interaction=nonstopmode' '-halt-on-error' '-output-directory=cache/paper_build' 'main.tex'
        if ($LASTEXITCODE -ne 0) { throw 'LaTeX cross-reference pass failed.' }
    }
    Copy-Item -LiteralPath 'cache/paper_build/main.pdf' -Destination 'main.pdf' -Force
} finally {
    Pop-Location
}
