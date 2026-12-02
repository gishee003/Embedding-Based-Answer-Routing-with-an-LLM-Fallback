@echo off
echo Installing pgvector for PostgreSQL 18...
set SRC=%TEMP%\pgvector_pg18
set PGROOT=C:\Program Files\PostgreSQL\18

copy /Y "%SRC%\lib\vector.dll" "%PGROOT%\lib\"
xcopy /Y /E "%SRC%\share\extension\*" "%PGROOT%\share\extension\"
if not exist "%PGROOT%\include\server\extension\vector" mkdir "%PGROOT%\include\server\extension\vector"
xcopy /Y /E "%SRC%\include\server\extension\vector\*" "%PGROOT%\include\server\extension\vector\"

echo.
echo pgvector files installed. Verifying...
dir "%PGROOT%\lib\vector.dll"
dir "%PGROOT%\share\extension\vector.control"
echo.
echo Done! You can now run: CREATE EXTENSION vector; in PostgreSQL.
pause
