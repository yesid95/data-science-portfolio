# Script para activar el entorno virtual del proyecto Data Science Portfolio
# Uso: .\activate_env.ps1

Write-Host "Activando entorno virtual para Data Science Portfolio..." -ForegroundColor Green

# Activar entorno virtual
& ".\venv\Scripts\Activate.ps1"

Write-Host "Entorno virtual activado!" -ForegroundColor Green
Write-Host "Proyecto: Data Science Portfolio" -ForegroundColor Cyan
Write-Host "Python: $(python --version)" -ForegroundColor Cyan
Write-Host "Paquetes principales instalados:" -ForegroundColor Cyan
Write-Host "   - pandas, numpy, matplotlib, seaborn" -ForegroundColor White
Write-Host "   - scikit-learn, tensorflow, keras" -ForegroundColor White
Write-Host "   - jupyter, notebook, opencv-python" -ForegroundColor White
Write-Host "   - textblob, vaderSentiment, wordcloud" -ForegroundColor White
Write-Host ""
Write-Host "Para desactivar el entorno, ejecuta: deactivate" -ForegroundColor Yellow