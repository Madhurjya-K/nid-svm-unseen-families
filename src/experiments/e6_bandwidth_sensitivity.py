"""Executable E6 entry point; shared dependencies documented in reproduction guide."""
import subprocess, sys
if __name__ == '__main__':
    subprocess.run([sys.executable, 'run_all_experiments.py', '--experiments', 'E6'], check=True)
