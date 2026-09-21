@echo off
rem Windows-host twin of zig-cc-win.sh: rustc spawns the linker through
rem CreateProcess, which cannot run a .sh, so this launcher hands the same
rem argument list to the .sh under Git's sh (on PATH in a Git Bash session).
sh "%~dp0zig-cc-win.sh" %*
