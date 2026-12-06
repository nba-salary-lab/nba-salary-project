$env:PATH = "C:\Users\Public\TinyTeX\bin\windows;" + $env:PATH
Set-Location $PSScriptRoot
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
Remove-Item main.aux, main.log, main.out -ErrorAction SilentlyContinue
Write-Host "Build finished: $PSScriptRoot\main.pdf"
