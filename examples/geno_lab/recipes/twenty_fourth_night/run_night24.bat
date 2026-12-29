@echo off
rem THE TWENTY-FOURTH NIGHT (examples/geno_lab/recipes/twenty_fourth_night/README.md): the walker practises in the game
rem itself, 256 times at once, and learns by trial. TO START IT: a double click on this file, on Simon's word alone, with
rem the charger in. It asks for no graphics card, ends by itself at half past seven in the morning, and is over at once
rem when its window is closed: his network as it was last judged is there then, in night\walker.znet.
setlocal
cd /d "%~dp0"
for %%f in (walker_trainer.exe night\walker.zon) do if not exist %%f (
    echo %%f is not where this file looks for it.
    pause
    exit /b 1
)
rem The minutes until the next half past seven that is an hour away or more, whatever the machine's language.
for /f "usebackq delims=" %%m in (`powershell -NoProfile -Command "$end = (Get-Date).Date.AddHours(7.5); if ($end -lt (Get-Date).AddHours(1)) { $end = $end.AddDays(1) }; [int][math]::Floor(($end - (Get-Date)).TotalMinutes)"`) do set MINUTES=%%m
echo He practises for %MINUTES% minutes. Leave this window open.
echo %DATE% %TIME% for %MINUTES% minutes >> night\console.txt
start "walker" /b /wait /belownormal walker_trainer.exe --run night --threads 16 --minutes %MINUTES% >> night\console.txt 2>&1
echo The night is over: %DATE% %TIME% >> night\console.txt
exit /b 0
