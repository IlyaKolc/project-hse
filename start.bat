@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ==========================================
echo   MOEX AI TERMINAL - Запуск сервера
echo ==========================================
echo.
echo На этом ПК:     http://127.0.0.1:8000
echo По сети/Wi-Fi:
python -c "import socket; print('\n'.join('  http://' + ip + ':8000' for ip in socket.gethostbyname_ex(socket.gethostname())[2] if not ip.startswith('127.')))"
echo.
echo Выберите режим:
echo   1 - ПК + локальная сеть / точка доступа (по умолчанию)
echo   2 - То же самое + внешний туннель (serveo.net)
echo.
set /p MODE="Введите 1 или 2 и нажмите Enter: "

if "%MODE%"=="2" (
    start "MOEX AI Tunnel" cmd /k "ssh -p 443 -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -R moexhse:80:127.0.0.1:8000 serveo.net"
)

echo.
echo Запуск uvicorn на 0.0.0.0:8000 (остановка: Ctrl+C)...
python -m uvicorn server:app --host 0.0.0.0 --port 8000
pause
