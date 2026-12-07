# 보고서 .tex -> .docx 변환. 사용: powershell -ExecutionPolicy Bypass -File docs\reports\make_docx.ps1
# 필요: python + pip install pypandoc_binary python-docx
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
python -m pip install -q pypandoc_binary python-docx
python "$here\tex2docx.py" "$here\20261206_ROMO_B_보고서.tex" "$here\20261206_ROMO_B_보고서.docx"
